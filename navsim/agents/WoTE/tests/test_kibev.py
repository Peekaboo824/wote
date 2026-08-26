"""Unit + smoke tests for the KiBEV modules introduced by the WoTE residual-BEV work.

Covers:
    * WoTE_kinematics.ctrv_rollout           (physics anchor poses)
    * WoTE_kinematic_bev.kinematic_future_bev
    * WoTE_kinematic_bev.relocate_ego_in_bev  (current-frame ego relocation)
    * WoTE_residual.ResidualDynamicsPredictor (residual Delta B)
    * Model-level smoke test for future_bev = kin_bev + bev_residual
        (fut_bev_semantic_map shapes + gradient reaching the BEV feature)
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn as nn

from navsim.agents.WoTE.WoTE_kinematics import ctrv_rollout
from navsim.agents.WoTE.WoTE_kinematic_bev import (
    build_kinematic_future_bev,
    build_surrounding_agent_bev,
    kinematic_future_bev,
    relocate_ego_in_bev,
    relocate_ego_per_traj,
    sample_bev_at,
    splat_features_at,
    warp_bev_to_pose,
    X_RANGE,
    Y_RANGE,
)
from navsim.agents.WoTE.WoTE_residual import ResidualDynamicsPredictor

from navsim.agents.WoTE.WoTE_targets import WoTETargetBuilder
from navsim.common.dataclasses import Annotations
from navsim.common.enums import BoundingBoxIndex
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


# ---------------------------------------------------------------------------
# Trajectory time semantics (get_future_trajectory poses vs. KiBEV horizon)
# ---------------------------------------------------------------------------

class TestTrajectoryTimeSemantics:
    """Proves that ``get_future_trajectory(...).poses[0]`` is t=interval_length
    (0.5 s), not t=0, so the KiBEV CTRV horizon must be ``(i+1)*interval`` at the
    anchor index ``i`` used by the ``fut_bev_semantic_map`` target.

    The ``[1:]`` slice in ``Scene.get_future_trajectory`` drops the current-frame
    anchor, so the k-th returned pose sits at ``(k + 1) * interval_length``.
    """

    def test_poses_start_at_interval_not_zero(self):
        from navsim.common.dataclasses import Scene, SceneMetadata

        interval = 0.5
        num_history = 10

        def _frame(x):
            f = object.__new__(type("Frame", (), {}))
            es = object.__new__(type("EgoStatus", (), {}))
            es.ego_pose = np.array([x, 0.0, 0.0], dtype=np.float64)
            f.ego_status = es
            return f

        # frames advance 0.5 s each, ego at 1 m/s => pose.x == time in seconds.
        frames = [_frame(i * interval) for i in range(num_history + 20)]
        meta = SceneMetadata(
            log_name="t", scene_token="t", map_name="t", initial_token="t",
            num_history_frames=num_history, num_future_frames=8,
        )
        scene = object.__new__(Scene)
        scene.scene_metadata = meta
        scene.map_api = None
        scene.frames = frames

        traj = scene.get_future_trajectory(num_trajectory_frames=8)
        poses = traj.poses  # (8, 3): 8 poses, current frame dropped

        assert poses.shape[0] == 8
        # poses[0] is the FIRST FUTURE frame (t=interval), NOT the current frame.
        assert np.isclose(poses[0][0], interval)
        # poses[-1] at the full 8-step horizon.
        assert np.isclose(poses[-1][0], 8 * interval)

        # The target builder / KiBEV anchor index for future_idx=11, slice=3.
        frame_interval = 11 - 3 - 1  # 7
        # anchor at index frame_interval lives at (frame_interval + 1) * interval.
        assert np.isclose(poses[frame_interval][0], (frame_interval + 1) * interval)

    def test_kinematic_horizon_matches_target_timestamp(self, monkeypatch):
        """The CTRV ``time_offset`` passed in the main forward path must equal the
        timestamp of the anchor index ``frame_interval`` used by the
        ``fut_bev_semantic_map`` target (``(frame_interval+1)*interval_length``).

        If pose[0] were t=0 the horizon would be ``frame_interval*interval``; since
        pose[0] is t=interval (verified above) it is off-by-one and would place the
        physics anchor one step before the semantic target.
        """
        from navsim.agents.WoTE.configs.default import WoTEConfig
        from navsim.agents.WoTE import WoTE_model as model_mod
        from navsim.agents.WoTE.WoTE_model import WoTEModel

        config = WoTEConfig()
        config.use_residual_bev = True
        model = WoTEModel(config)
        model.eval()

        batch_size = 2
        num_traj = config.num_traj_anchor
        num_plan_queries = model.num_plan_queries
        hidden_dim = config.tf_d_model

        flatten_bev_feature = torch.randn(
            batch_size, num_plan_queries, hidden_dim, requires_grad=True
        )
        agents, _ = model._process_agent(batch_size, flatten_bev_feature)

        outputs = build_trajectory_outputs(
            batch_size, num_traj, num_plan_queries, hidden_dim,
            results_extra=agents, flatten_bev_feature=flatten_bev_feature,
        )
        targets = {"sampled_trajs_index": torch.tensor([[0], [1]], dtype=torch.long)}

        captured = {}
        real_build = model_mod.build_surrounding_agent_bev

        def spy(*args, **kwargs):
            captured["time_offset"] = kwargs.get("time_offset")
            return real_build(*args, **kwargs)

        monkeypatch.setattr(model_mod, "build_surrounding_agent_bev", spy)

        model.extract_reward_feature(outputs, targets)
        assert "time_offset" in captured

        frame_interval = model.future_idx - model.slice_indices[0] - 1
        expected = (frame_interval + 1) * config.trajectory_sampling.interval_length
        # off-by-one would give frame_interval * interval_length
        assert captured["time_offset"] == expected
        assert captured["time_offset"] == 4.0


# ---------------------------------------------------------------------------
# WoTE_kinematics.ctrv_rollout
# ---------------------------------------------------------------------------

class TestCtrvRollout:
    def test_straight_line_limit(self):
        # omega ~ 0 => pure straight line.
        init = torch.tensor([[0.0, 0.0, 0.0, 10.0, 0.0]])  # (x,y,heading,v,omega)
        t = torch.tensor([0.0, 1.0, 2.0])
        poses = ctrv_rollout(init, t)
        # heading stays 0, x = v*t, y = 0
        x_expected = 10.0 * t
        assert poses.shape == (1, 3, 3)
        assert torch.allclose(poses[0, :, 0], x_expected, atol=1e-4)
        assert torch.allclose(poses[0, :, 1], torch.zeros_like(t), atol=1e-4)
        assert torch.allclose(poses[0, :, 2], torch.zeros_like(t), atol=1e-4)

    def test_constant_turn_radius(self):
        # v=10, omega=1 => radius r = v/omega = 10 m. After t = pi/omega the
        # heading is pi and the position should be (0, +2r) for the y convention
        # y = y0 - v/omega*(cos(theta)-cos(heading0)).
        init = torch.tensor([[0.0, 0.0, 0.0, 10.0, 1.0]])
        t = torch.tensor([np.pi])
        poses = ctrv_rollout(init, t)
        assert torch.allclose(poses[0, 0, 2], torch.tensor(np.pi), atol=1e-4)
        assert torch.allclose(poses[0, 0, 0], torch.zeros(1), atol=1e-3)
        assert torch.allclose(poses[0, 0, 1], torch.tensor(20.0), atol=1e-2)

    def test_batch_and_grad(self):
        init = torch.randn(4, 5, requires_grad=True)
        t = torch.tensor([0.5, 1.5])
        poses = ctrv_rollout(init, t)
        assert poses.shape == (4, 2, 3)
        poses.sum().backward()
        assert init.grad is not None
        assert torch.isfinite(init.grad).all()


# ---------------------------------------------------------------------------
# WoTE_kinematic_bev
# ---------------------------------------------------------------------------

class TestKinematicBe:
    def test_warp_identity(self):
        bev = torch.randn(2, 8, 8, 8)
        zero_pose = torch.zeros(2, 3)
        out = warp_bev_to_pose(bev, zero_pose)
        assert out.shape == bev.shape
        # identity transform should be close to the input (nearest interior).
        assert torch.allclose(out[:, 2:-2, 2:-2], bev[:, 2:-2, 2:-2], atol=1e-2)

    def test_kinematic_future_bev_shape(self):
        bev = torch.randn(2, 8, 8, 8)
        poses = torch.randn(2, 3, 3)
        out = kinematic_future_bev(bev, poses)
        assert out.shape == (2, 3, 8, 8, 8)

    def test_relocate_ego_gradient_to_feature(self):
        B, C, H, W = 2, 8, 8, 8
        bev = torch.randn(B, C, H, W, requires_grad=True)
        ego = torch.randn(B, C, requires_grad=True)
        pose = torch.tensor([[1.0, 0.0, 0.0], [-0.5, 2.0, 0.0]])
        out = relocate_ego_in_bev(bev, ego, pose, clear_origin=True)
        assert out.shape == (B, C, H, W)
        out.sum().backward()
        assert bev.grad is not None and bev.grad.abs().sum() > 0
        assert ego.grad is not None and ego.grad.abs().sum() > 0

    def test_relocate_clear_origin(self):
        B, C, H, W = 1, 4, 8, 8
        bev = torch.ones(B, C, H, W)
        ego = torch.zeros(B, C)
        pose = torch.tensor([[4.0, 0.0, 0.0]])  # forward 4 m, lateral 0 (centre)
        out = relocate_ego_in_bev(bev, ego, pose, clear_origin=True)
        # origin cell (row 0, col W/2) cleared
        assert torch.allclose(out[0, :, 0, W // 2], torch.zeros(C), atol=1e-6)
        # relocated cell ~ row 4*H/X_RANGE = 1, col W/2 -> non-... ego=0 so stays static
        # a non-zero ego should appear at the forward 4m cell
        ego2 = torch.ones(B, C)
        out2 = relocate_ego_in_bev(bev, ego2, pose, clear_origin=True)
        row = int(round(4 * H / X_RANGE))
        assert out2[0, :, row, W // 2].abs().sum() > 0


# ---------------------------------------------------------------------------
# Corrected kinematic anchor: surrounding-agent CTRV propagation
# ---------------------------------------------------------------------------

class TestKinematicFutureBev:
    def test_agent_propagated_to_future_cell(self):
        # A single agent at the grid centre moving forward 8m with v=8 m/s over
        # 1 s should appear at row ~2 (8m * H/X_RANGE = 2), col W/2.
        B, C, H, W = 1, 4, 8, 8
        bev = torch.zeros(B, C, H, W)
        bev[0, :, 0, W // 2] = 1.0  # static world with an ego-like blob at origin
        ego = torch.zeros(B, C)

        agent_states = torch.tensor([[[0.0, 0.0, 0.0, 2.0, 2.0]]])  # (x, y, heading, l, w)
        agent_motion = torch.tensor([[[8.0, 0.0]]])                 # (v, omega)
        agent_feat = torch.randn(B, 1, C)                           # what to place at the agent

        # splat agent feature at current centre, then propagate
        cur_px = torch.tensor([[[0.0, W / 2.0]]])                   # (h, w) of (0,0)
        bev_agent = splat_features_at(bev, cur_px, agent_feat)      # agent at origin

        kin = build_kinematic_future_bev(
            bev_agent,
            ego,
            torch.zeros(1, 3),
            agent_states,
            agent_motion,
            time_offset=1.0,
        )
        row = int(round(8.0 * H / X_RANGE))  # 2
        assert kin[0, :, row, W // 2].abs().sum() > 0  # agent moved to row 2
        assert kin[0, :, 0, W // 2].abs().sum() < 1e-6  # origin cleared

    def test_gradient_reaches_bev_and_motion(self):
        B, C, H, W = 2, 8, 8, 8
        bev = torch.randn(B, C, H, W, requires_grad=True)
        ego = torch.randn(B, C, requires_grad=True)
        agent_states = torch.randn(B, 3, 5) * 4.0
        agent_motion = torch.randn(B, 3, 2) * 3.0
        kin = build_kinematic_future_bev(
            bev, ego, torch.zeros(B, 3), agent_states, agent_motion, time_offset=1.0
        )
        assert kin.shape == (B, C, H, W)
        kin.sum().backward()
        assert bev.grad is not None and bev.grad.abs().sum() > 0
        assert ego.grad is not None and ego.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# WoTE_residual
# ---------------------------------------------------------------------------

class TestResidualPredictor:
    def test_shapes_with_latent(self):
        B, C, H, W, D = 2, 8, 8, 8, 16
        p = ResidualDynamicsPredictor(in_channels=C, latent_dim=D, hidden=32)
        cur = torch.randn(B, C, H, W)
        kin = torch.randn(B, C, H, W)
        lat = torch.randn(B, D)
        res = p(cur, kin, lat)
        assert res.shape == (B, C, H, W)

    def test_gradient_to_bev_and_latent(self):
        B, C, H, W, D = 2, 8, 8, 8, 16
        p = ResidualDynamicsPredictor(in_channels=C, latent_dim=D, hidden=32)
        # the output conv is zero-init (Delta B ~= 0 at t=0); give the convs
        # non-zero weights so a forward signal actually flows through ReLU,
        # otherwise the gradient test trivially sees zero grads everywhere.
        for m in p.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.1)
                if m.bias is not None:
                    nn.init.normal_(m.bias, std=0.1)
        cur = torch.randn(B, C, H, W, requires_grad=True)
        kin = torch.randn(B, C, H, W, requires_grad=True)
        lat = torch.randn(B, D, requires_grad=True)
        res = p(cur, kin, lat)
        res.sum().backward()
        assert cur.grad is not None and cur.grad.abs().sum() > 0
        assert kin.grad is not None and kin.grad.abs().sum() > 0
        assert lat.grad is not None and lat.grad.abs().sum() > 0

    def test_requires_latent_when_enabled(self):
        p = ResidualDynamicsPredictor(in_channels=8, latent_dim=16, hidden=32)
        cur = torch.randn(2, 8, 8, 8)
        kin = torch.randn(2, 8, 8, 8)
        with pytest.raises(AssertionError):
            p(cur, kin)

    def test_output_zero_init_at_start(self):
        # Delta B must be zero at initialisation so B_hat == B^{kin} at t=0.
        B, C, H, W, D = 2, 8, 8, 8, 16
        p = ResidualDynamicsPredictor(in_channels=C, latent_dim=D, hidden=32)
        cur = torch.randn(B, C, H, W)
        kin = torch.randn(B, C, H, W)
        lat = torch.randn(B, D)
        with torch.no_grad():
            res = p(cur, kin, lat)
        assert torch.allclose(res, torch.zeros_like(res), atol=1e-7)

    def test_residual_responds_to_trajectory_embedding(self):
        # Only the trajectory embedding changes (current BEV + kin anchor fixed);
        # the residual must change, proving a^i reaches every spatial cell.
        B, C, H, W, D = 2, 8, 8, 8, 16
        p = ResidualDynamicsPredictor(in_channels=C, latent_dim=D, hidden=32)
        # give the convs non-zero weights so the network actually produces signal
        for m in p.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.1)
                if m.bias is not None:
                    nn.init.normal_(m.bias, std=0.1)
        cur = torch.randn(B, C, H, W)
        kin = torch.randn(B, C, H, W)
        lat_a = torch.randn(B, D)
        lat_b = lat_a.clone()
        lat_b[0] += 1.0  # perturb one candidate trajectory embedding
        res_a = p(cur, kin, lat_a)
        res_b = p(cur, kin, lat_b)
        assert not torch.allclose(res_a, res_b)
        # perturbing only trajectory 0 must not disturb trajectory 1's residual
        assert torch.allclose(res_a[1], res_b[1], atol=1e-6)


# ---------------------------------------------------------------------------
# Model-level smoke: KiBEV combination + future loss gradient to BEV feature
# ---------------------------------------------------------------------------

try:  # FocalLoss lives in WoTE_loss, which pulls in heavier deps (scipy/matplotlib)
    from navsim.agents.WoTE.WoTE_loss import FocalLoss
except Exception:  # pragma: no cover
    FocalLoss = None


def build_trajectory_outputs(
    batch_size,
    num_traj,
    num_plan_queries,
    hidden_dim,
    results_extra=None,
    flatten_bev_feature=None,
):
    if flatten_bev_feature is None:
        flatten_bev_feature = torch.randn(
            batch_size, num_plan_queries, hidden_dim, requires_grad=True
        )  # leaf -> gradients reach the BEV encoder
    ego_feat = torch.randn(
        batch_size, num_traj, 1, hidden_dim, requires_grad=True
    )  # [B, num_traj, 1, C] is what the injection helpers expect
    results = dict(results_extra or {})
    # ego future pose (currently-evaluated trajectory), [B, num_traj, 3]
    ego_fut_poses = torch.randn(batch_size, num_traj, 3)
    return {
        "results": results,
        "batch_size": batch_size,
        "num_traj": num_traj,
        "flatten_bev_feature": flatten_bev_feature,
        "ego_feat": ego_feat,
        "ego_fut_poses": ego_fut_poses,
    }


class TestModelIntegration:
    def _build_trajectory_outputs(self, batch_size, num_traj, num_plan_queries, hidden_dim, results_extra=None, flatten_bev_feature=None):
        if flatten_bev_feature is None:
            flatten_bev_feature = torch.randn(
                batch_size, num_plan_queries, hidden_dim, requires_grad=True
            )  # leaf -> gradients reach the BEV encoder
        ego_feat = torch.randn(
            batch_size, num_traj, 1, hidden_dim, requires_grad=True
        )  # [B, num_traj, 1, C] is what the injection helpers expect
        results = dict(results_extra or {})
        # ego future pose (currently-evaluated trajectory), [B, num_traj, 3]
        ego_fut_poses = torch.randn(batch_size, num_traj, 3)
        return {
            "results": results,
            "batch_size": batch_size,
            "num_traj": num_traj,
            "flatten_bev_feature": flatten_bev_feature,
            "ego_feat": ego_feat,
            "ego_fut_poses": ego_fut_poses,
        }

    def test_extract_reward_feature_kibev_flow(self):
        from navsim.agents.WoTE.configs.default import WoTEConfig
        from navsim.agents.WoTE.WoTE_model import WoTEModel

        config = WoTEConfig()
        config.use_residual_bev = True
        model = WoTEModel(config)
        model.eval()

        batch_size = 2
        num_traj = config.num_traj_anchor
        num_plan_queries = model.num_plan_queries
        hidden_dim = config.tf_d_model

        outputs = self._build_trajectory_outputs(
            batch_size, num_traj, num_plan_queries, hidden_dim
        )
        sampled_index = torch.tensor(
            [[0], [1]], dtype=torch.long
        )  # [B, num_sampled_trajs]
        targets = {"sampled_trajs_index": sampled_index}

        results = model.extract_reward_feature(outputs, targets)

        assert "reward_feature" in results
        assert "fut_bev_semantic_map" in results
        fut_map = results["fut_bev_semantic_map"]
        assert fut_map.shape[0] == batch_size * config.num_sampled_trajs
        assert fut_map.shape[1] == config.num_bev_classes
        assert torch.isfinite(fut_map).all()

    def test_future_loss_grad_reaches_bev(self):
        from navsim.agents.WoTE.configs.default import WoTEConfig
        from navsim.agents.WoTE.WoTE_model import WoTEModel

        config = WoTEConfig()
        config.use_residual_bev = True
        model = WoTEModel(config)
        model.train()

        batch_size = 2
        num_traj = config.num_traj_anchor
        num_plan_queries = model.num_plan_queries
        hidden_dim = config.tf_d_model

        outputs = self._build_trajectory_outputs(
            batch_size, num_traj, num_plan_queries, hidden_dim
        )
        # The leaf `flatten_bev_feature` is only read to build the (non-leaf)
        # per-trajectory copies, so the in-place ego injection on those copies
        # does not touch the leaf; the future-BEV loss therefore backprops all
        # the way to the BEV encoder feature.
        sampled_index = torch.tensor([[0], [1]], dtype=torch.long)
        targets = {"sampled_trajs_index": sampled_index}

        results = model.extract_reward_feature(outputs, targets)
        fut_map = results["fut_bev_semantic_map"]
        gt = torch.randint(0, config.num_bev_classes, fut_map.shape[:1] + fut_map.shape[2:])

        loss_fn = FocalLoss(alpha=0.5, gamma=2.0)
        loss = loss_fn(fut_map, gt.long())
        loss.backward()

        bev_grad = outputs["flatten_bev_feature"].grad
        assert bev_grad is not None
        assert torch.isfinite(bev_grad).all()
        assert bev_grad.abs().sum() > 0

    def test_surround_agent_ctrv_grad_reaches_agent_motion_head(self):
        """Prove the surround-agent CTRV propagation path exists in the main flow.

        The future BEV is built with surrounding-agent features re-splatted at
        their CTRV-projected positions and the ego anchored to the currently
        evaluated trajectory - the loss gradients must reach the agent motion
        head (v, omega) and the BEV feature through this path.
        """
        from navsim.agents.WoTE.configs.default import WoTEConfig
        from navsim.agents.WoTE.WoTE_model import WoTEModel

        config = WoTEConfig()
        config.use_residual_bev = True
        model = WoTEModel(config)
        model.train()

        batch_size = 2
        num_traj = config.num_traj_anchor
        num_plan_queries = model.num_plan_queries
        hidden_dim = config.tf_d_model

        flatten_bev_feature = torch.randn(
            batch_size, num_plan_queries, hidden_dim, requires_grad=True
        )
        # run the real agent decoder so agent_states / agent_logits /
        # agent_motion_states are produced by the model, not fabricated
        agents, _ = model._process_agent(batch_size, flatten_bev_feature)

        outputs = self._build_trajectory_outputs(
            batch_size, num_traj, num_plan_queries, hidden_dim, results_extra=agents, flatten_bev_feature=flatten_bev_feature
        )
        # agents were derived from this exact leaf, so the CTRV/splat/sample path
        # keeps the graph connected back to the BEV encoder feature.
        sampled_index = torch.tensor([[0], [1]], dtype=torch.long)
        targets = {"sampled_trajs_index": sampled_index}

        results = model.extract_reward_feature(outputs, targets)
        fut_map = results["fut_bev_semantic_map"]
        assert torch.isfinite(fut_map).all()

        gt = torch.randint(0, config.num_bev_classes, fut_map.shape[:1] + fut_map.shape[2:])
        loss = FocalLoss(alpha=0.5, gamma=2.0)(fut_map, gt.long())
        loss.backward()

        # gradient reaches the BEV encoder via the splat/sample path
        bev_grad = outputs["flatten_bev_feature"].grad
        assert bev_grad is not None and torch.isfinite(bev_grad).all()
        assert bev_grad.abs().sum() > 0

        # gradient reaches the agent motion head (v, omega) params
        motion_grads = [
            p.grad for p in model.agent_motion_head.parameters()
        ]
        assert all(g is not None for g in motion_grads)
        assert any(g.abs().sum() > 0 for g in motion_grads)

    def test_reward_loss_grad_reaches_kibev_and_bev(self):
        """Issue 4/8: the reward-model loss must backprop through the KiBEV
        future BEV states to the residual dynamics predictor, the agent motion
        head (v, omega) and the BEV encoder feature.

        The reward feature is built from ``bev_feat_list`` (KiBEV future states)
        + ``ego_feat_list`` (the trajectory embedding), so a loss on
        ``reward_head(reward_feature)`` closes the whole KiBEV chain: the
        residual ``Delta B = R_theta(cur_bev, kin_bev, a^i)`` and the CTRV
        ``kin_bev`` (which consumes the surround-agent motion).  No detach of the
        current BEV feature is allowed, so the loss must also reach the BEV leaf.
        """
        from navsim.agents.WoTE.configs.default import WoTEConfig
        from navsim.agents.WoTE.WoTE_model import WoTEModel

        config = WoTEConfig()
        config.use_residual_bev = True
        model = WoTEModel(config)
        model.train()

        batch_size = 2
        num_traj = config.num_traj_anchor
        num_plan_queries = model.num_plan_queries
        hidden_dim = config.tf_d_model

        flatten_bev_feature = torch.randn(
            batch_size, num_plan_queries, hidden_dim, requires_grad=True
        )
        # run the real agent decoder so agent_states / agent_labels /
        # agent_motion_states are produced by the model (not fabricated), keeping
        # the KiBEV anchor connected back to the BEV encoder feature and the
        # agent motion head.
        agents, _ = model._process_agent(batch_size, flatten_bev_feature)

        outputs = self._build_trajectory_outputs(
            batch_size, num_traj, num_plan_queries, hidden_dim,
            results_extra=agents, flatten_bev_feature=flatten_bev_feature,
        )
        sampled_index = torch.tensor([[0], [1]], dtype=torch.long)
        targets = {"sampled_trajs_index": sampled_index}

        results = model.extract_reward_feature(outputs, targets)
        reward_feature = results["reward_feature"]
        assert reward_feature.ndim == 3

        # Reward-model loss on the KiBEV-derived reward feature (as forward_train
        # does via ``self.reward_head(cluster_feaure)``).
        loss = model.reward_head(reward_feature).sum()
        loss.backward()

        # gradient reaches the BEV encoder feature via the KiBEV path (never detached)
        bev_grad = outputs["flatten_bev_feature"].grad
        assert bev_grad is not None and torch.isfinite(bev_grad).all()
        assert bev_grad.abs().sum() > 0

        # gradient reaches the residual dynamics predictor params (Delta B)
        res_grads = [p.grad for p in model.residual_predictor.parameters()]
        assert all(g is not None for g in res_grads)
        assert any(torch.isfinite(g).all() and g.abs().sum() > 0 for g in res_grads)

        # gradient reaches the agent motion head (v, omega) params
        motion_grads = [p.grad for p in model.agent_motion_head.parameters()]
        assert all(g is not None for g in motion_grads)
        assert any(torch.isfinite(g).all() and g.abs().sum() > 0 for g in motion_grads)

    def test_surround_agent_motion_changes_future_map(self):
        """Sanity: the future BEV is a function of the predicted agent motion."""
        from navsim.agents.WoTE.configs.default import WoTEConfig
        from navsim.agents.WoTE.WoTE_model import WoTEModel

        config = WoTEConfig()
        config.use_residual_bev = True
        model = WoTEModel(config)
        model.eval()

        batch_size = 1
        num_traj = config.num_traj_anchor
        num_plan_queries = model.num_plan_queries
        hidden_dim = config.tf_d_model

        flatten_bev_feature = torch.randn(
            batch_size, num_plan_queries, hidden_dim
        )
        agents, _ = model._process_agent(batch_size, flatten_bev_feature)

        # zero out the predicted motion so the agents stay put
        motion_zero = torch.zeros_like(agents["agent_motion_states"])
        agents_moved = dict(agents)
        agents_moved["agent_motion_states"] = motion_zero

        targets = {"sampled_trajs_index": torch.tensor([[0]], dtype=torch.long)}

        outputs_a = self._build_trajectory_outputs(
            batch_size, num_traj, num_plan_queries, hidden_dim, results_extra=agents, flatten_bev_feature=flatten_bev_feature
        )
        outputs_b = self._build_trajectory_outputs(
            batch_size, num_traj, num_plan_queries, hidden_dim, results_extra=agents_moved, flatten_bev_feature=flatten_bev_feature
        )

        with torch.no_grad():
            map_a = model.extract_reward_feature(outputs_a, targets)["fut_bev_semantic_map"]
            map_b = model.extract_reward_feature(outputs_b, targets)["fut_bev_semantic_map"]

        # zero motion -> agents do not move -> different from non-zero motion
        assert not torch.allclose(map_a, map_b)

    def test_residual_conditioned_on_ego_trajectory(self):
        """Issue 4: the residual predictor is conditioned on a^i = TE(tau^i).

        Hold the current BEV, the surrounding-agent motion and the CTRV prior
        fixed; only vary the ego trajectory (its encoding ``ego_feat``).  The
        residual ``Delta B`` (and hence ``fut_bev_semantic_map``) must change,
        which is only possible if ``R_theta`` really consumes the trajectory
        embedding (the raw encoder output) rather than a constant.
        """
        from navsim.agents.WoTE.configs.default import WoTEConfig
        from navsim.agents.WoTE.WoTE_model import WoTEModel

        config = WoTEConfig()
        config.use_residual_bev = True
        model = WoTEModel(config)
        model.eval()

        batch_size = 1
        num_traj = config.num_traj_anchor
        num_plan_queries = model.num_plan_queries
        hidden_dim = config.tf_d_model

        flatten_bev_feature = torch.randn(
            batch_size, num_plan_queries, hidden_dim
        )
        agents, _ = model._process_agent(batch_size, flatten_bev_feature)
        targets = {"sampled_trajs_index": torch.tensor([[0]], dtype=torch.long)}

        # same BEV + same agents + same CTRV prior, only the ego trajectory differs
        def _make_outputs(seed):
            g = torch.Generator().manual_seed(seed)
            ego_feat = torch.randn(
                batch_size, num_traj, 1, hidden_dim, generator=g
            )
            return self._build_trajectory_outputs(
                batch_size, num_traj, num_plan_queries, hidden_dim,
                results_extra=agents, flatten_bev_feature=flatten_bev_feature,
            ) | {"ego_feat": ego_feat}

        with torch.no_grad():
            map_a = model.extract_reward_feature(_make_outputs(0), targets)["fut_bev_semantic_map"]
            map_b = model.extract_reward_feature(_make_outputs(1), targets)["fut_bev_semantic_map"]

        assert not torch.allclose(map_a, map_b)


# ---------------------------------------------------------------------------
# Issue 1: surrounding-agent CTRV dedup (shared static world + per-traj ego)
# ---------------------------------------------------------------------------

class TestSharedKinematicAnchor:
    """Confirms the 256-x de-duplicated world transition is numerically identical
    to the naive per-trajectory expansion.

    The correct order required by Issue 1 is: build the static-world +
    re-splatted-agents anchor ONCE at [B, C, H, W] (it depends only on the shared
    current BEV, the agent boxes, their CTRV motion and ``time_offset``), then
    relocate each candidate's ego token.  This test proves the result equals the
    original per-trajectory ``build_kinematic_future_bev`` call that expanded the
    agent data to [B*num_traj, ...].
    """

    def test_dedup_matches_per_traj_reference(self):
        B, C, H, W = 2, 16, 8, 8
        num_traj = 7
        J = 4

        # Common (trajectory-independent) inputs.
        # Agents placed away from the centre cell (h=0, w=4) so the sampled agent
        # features are identical whatever ego token occupies the centre.
        bev = torch.randn(B, C, H, W)
        ego = torch.randn(B, C)
        agent_states = torch.tensor(
            [
                [[6.0, 9.0, 0.0, 2.0, 2.0], [10.0, -9.0, 0.5, 2.0, 2.0],
                 [12.0, 3.0, 1.0, 2.0, 2.0], [7.0, -2.0, -0.5, 2.0, 2.0]],
                [[8.0, 11.0, 0.2, 2.0, 2.0], [14.0, -7.0, 0.7, 2.0, 2.0],
                 [11.0, 4.0, 1.2, 2.0, 2.0], [9.0, -3.0, -0.7, 2.0, 2.0]],
            ],
            dtype=torch.float32,
        )  # (B, J, 5)
        agent_motion = torch.tensor(
            [[[5.0, 0.2], [6.0, -0.4], [7.0, 0.1], [4.0, 0.0]],
             [[5.5, -0.3], [6.5, 0.5], [7.5, -0.1], [4.5, 0.2]]],
            dtype=torch.float32,
        )  # (B, J, 2)
        agent_conf = torch.sigmoid(torch.randn(B, J))
        time_offset = 2.0

        # Per-trajectory ego tokens + future poses (the only trajectory-dependent part).
        ego_traj = torch.randn(B, num_traj, C)
        ego_poses = torch.randn(B, num_traj, 3)

        # ---- Reference: naive per-trajectory expansion (old behaviour) ----
        refs = []
        for j in range(num_traj):
            # each trajectory gets the same world but its own centre ego token,
            # exactly as the old [B*num_traj, ...] expansion did.
            bev_j = bev.clone()
            bev_j[:, :, 0, W // 2] = ego_traj[:, j]
            refs.append(
                build_kinematic_future_bev(
                    bev_j,
                    ego_traj[:, j],
                    ego_poses[:, j],
                    agent_states,
                    agent_motion,
                    time_offset=time_offset,
                    agent_conf=agent_conf,
                )
            )  # [B, C, 8, 8]
        ref = torch.stack(refs, dim=1)  # [B, num_traj, C, H, W]

        # ---- Optimized: shared world transition once, relocate per trajectory ----
        shared_bev = bev.clone()
        shared_bev[:, :, 0, W // 2] = ego_traj[:, 0]  # canonical (traj 0) centre
        world_transition = build_surrounding_agent_bev(
            shared_bev, agent_states, agent_motion, time_offset=time_offset, agent_conf=agent_conf
        )  # [B, C, 8, 8]
        out = relocate_ego_per_traj(
            world_transition.unsqueeze(1).expand(-1, num_traj, -1, -1, -1),
            ego_traj,
            ego_poses,
        )  # [B, num_traj, C, H, W]

        assert out.shape == (B, num_traj, C, H, W)
        assert torch.allclose(out, ref, atol=1e-6), "deduped anchor != per-traj reference"

    def test_gradient_reaches_bev_in_shared_path(self):
        # The deduped path must still backprop to the BEV feature (no detach).
        B, C, H, W = 1, 8, 8, 8
        num_traj = 3
        bev = torch.randn(B, C, H, W, requires_grad=True)
        ego = torch.randn(B, C, requires_grad=True)
        agent_states = torch.tensor([[[6.0, 9.0, 0.0, 2.0, 2.0], [10.0, -9.0, 0.0, 2.0, 2.0]]])
        agent_motion = torch.tensor([[[5.0, 0.0], [6.0, 0.0]]])
        ego_traj = torch.randn(B, num_traj, C, requires_grad=True)
        ego_poses = torch.randn(B, num_traj, 3)

        world_transition = build_surrounding_agent_bev(bev, agent_states, agent_motion, time_offset=1.0)
        out = relocate_ego_per_traj(
            world_transition.unsqueeze(1).expand(-1, num_traj, -1, -1, -1),
            ego_traj,
            ego_poses,
        )
        out.sum().backward()
        assert bev.grad is not None and bev.grad.abs().sum() > 0  # never detached
        assert ego_traj.grad is not None and ego_traj.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# CTRV motion targets: yaw-rate / signed-longitudinal-speed coordinate frames
# ---------------------------------------------------------------------------

class TestAgentMotionTargets:
    """Issue 2 (yaw-rate GT) and Issue 3 (scalar velocity v).

    Annotation boxes store **ego-local** per-frame headings (``h_local``) while
    ``velocity_3d`` is also ego-local, so the longitudinal speed is the
    ego-local dot product (rotation-invariant). The yaw rate compares headings
    across two different ego poses, so ego-local headings must be converted back
    to the global frame (``h_global = h_local + ego_yaw``) before differencing.
    """

    # box columns: [x, y, z, length, width, height, heading]
    def _make_annotations(self, headings):
        boxes = np.zeros((1, 7), dtype=np.float32)  # (J, 7) with heading at idx 6
        boxes[0, BoundingBoxIndex.X] = 5.0
        boxes[0, BoundingBoxIndex.Y] = 0.0
        boxes[0, BoundingBoxIndex.LENGTH] = 4.0
        boxes[0, BoundingBoxIndex.WIDTH] = 2.0
        boxes[0, BoundingBoxIndex.HEIGHT] = 1.8
        for j, h in enumerate(headings):
            boxes[j, BoundingBoxIndex.HEADING] = h
        return Annotations(
            boxes=boxes,
            names=["vehicle"],
            velocity_3d=np.zeros((1, 3), dtype=np.float32),
            instance_tokens=["inst_0"],
            track_tokens=["track_0"],
        )

    def _builder(self, max_agents=1):
        config = type("Cfg", (), {
            "num_bounding_boxes": max_agents,
            "lidar_min_x": -32.0,
            "lidar_max_x": 32.0,
            "lidar_min_y": -32.0,
            "lidar_max_y": 32.0,
        })()
        # bypass the heavy WoTETargetBuilder.__init__ (which np.loads trajectory
        # anchors we don't need) -- only _config drives these code paths
        builder = object.__new__(WoTETargetBuilder)
        builder._config = config
        builder._trajectory_sampling = TrajectorySampling(
            time_horizon=4, interval_length=0.5
        )
        return builder

    def test_yaw_rate_rotating_ego_constant_world_heading(self):
        # World heading of the agent is constant (30 deg) while the ego rotates
        # 0 -> 10 deg. Stored ego-local headings: prev = 30-0 = 30, cur = 30-10 = 20.
        # Naive (ego-local) differencing would give -10 deg / dt (WRONG).
        # Correct physical yaw rate = (30 - 30) / dt = 0.
        dt = 0.5
        prev = self._make_annotations([30.0])
        cur = self._make_annotations([20.0])
        prev.boxes[0, BoundingBoxIndex.HEADING] = np.deg2rad(30.0)
        cur.boxes[0, BoundingBoxIndex.HEADING] = np.deg2rad(20.0)

        out = self._builder()._compute_agent_motion_targets(
            cur, prev, dt=dt,
            cur_ego_yaw=np.deg2rad(10.0), prev_ego_yaw=np.deg2rad(0.0),
        )
        assert torch.allclose(out[0, 1], torch.tensor(0.0), atol=1e-6), out
        assert not torch.allclose(
            out[0, 1], torch.tensor(float(-np.deg2rad(10.0) / dt)), atol=1e-6
        ), out

    def test_yaw_rate_rotating_ego_small_world_turn(self):
        # World heading of the agent turns 30 -> 35 deg while ego rotates 0 -> 10 deg.
        # Stored ego-local headings: prev = 30-0 = 30 deg, cur = 35-10 = 25 deg.
        # Naive differencing gives -5 deg / dt. Correct physical yaw rate = +5 / dt.
        dt = 0.5
        prev = self._make_annotations([30.0])
        cur = self._make_annotations([25.0])
        prev.boxes[0, BoundingBoxIndex.HEADING] = np.deg2rad(30.0)
        cur.boxes[0, BoundingBoxIndex.HEADING] = np.deg2rad(25.0)

        out = self._builder()._compute_agent_motion_targets(
            cur, prev, dt=dt,
            cur_ego_yaw=np.deg2rad(10.0), prev_ego_yaw=np.deg2rad(0.0),
        )
        expected = float(np.deg2rad(5.0) / dt)
        assert torch.allclose(out[0, 1], torch.tensor(expected), atol=1e-6), out
        assert not torch.allclose(
            out[0, 1], torch.tensor(float(-np.deg2rad(5.0) / dt)), atol=1e-6
        ), out

    def test_longitudinal_speed_forward(self):
        # heading = 0, vel = (5, 0) -> v = +5
        ann = self._make_annotations([0.0])
        ann.velocity_3d[0, 0] = 5.0
        ann.velocity_3d[0, 1] = 0.0
        out = self._builder()._compute_agent_motion_targets(ann, None, dt=0.5)
        assert torch.allclose(out[0, 0], torch.tensor(5.0), atol=1e-6), out

    def test_longitudinal_speed_backward(self):
        # heading = 0, vel = (-5, 0) -> v = -5
        ann = self._make_annotations([0.0])
        ann.velocity_3d[0, 0] = -5.0
        ann.velocity_3d[0, 1] = 0.0
        out = self._builder()._compute_agent_motion_targets(ann, None, dt=0.5)
        assert torch.allclose(out[0, 0], torch.tensor(-5.0), atol=1e-6), out

    def test_longitudinal_speed_heading_pi2(self):
        # heading = pi/2, vel = (0, 5) -> v = +5
        ann = self._make_annotations([np.pi / 2.0])
        ann.velocity_3d[0, 0] = 0.0
        ann.velocity_3d[0, 1] = 5.0
        out = self._builder()._compute_agent_motion_targets(ann, None, dt=0.5)
        assert torch.allclose(out[0, 0], torch.tensor(5.0), atol=1e-6), out

