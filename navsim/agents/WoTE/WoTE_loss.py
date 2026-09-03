from typing import Dict
from matplotlib import scale
from scipy.optimize import linear_sum_assignment

import torch
import torch.nn.functional as F

import os
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from matplotlib.colors import ListedColormap, BoundaryNorm
from typing import Dict, Any

from navsim.agents.WoTE.WoTE_feedback import (
    build_planning_corridor,
    add_planned_ego_to_future_target,
)

def _get_agent_loss_weights(config):
    """
    Return agent detection loss / Hungarian matching weights.

    KiBEV explicitly depends on the predicted agent boxes and confidence.
    Silently falling back to zero weights would disable both:
        1. direct agent detection supervision;
        2. meaningful Hungarian assignment.

    Therefore missing or invalid weights are treated as configuration errors.
    """
    required = [
        "agent_class_weight",
        "agent_box_weight",
    ]

    missing = [
        name
        for name in required
        if not hasattr(config, name)
    ]

    if missing:
        raise AttributeError(
            "Missing required agent detection configuration: "
            + ", ".join(missing)
        )

    class_weight = float(config.agent_class_weight)
    box_weight = float(config.agent_box_weight)

    if class_weight < 0.0:
        raise ValueError(
            f"agent_class_weight must be >= 0, got {class_weight}"
        )

    if box_weight < 0.0:
        raise ValueError(
            f"agent_box_weight must be >= 0, got {box_weight}"
        )

    if class_weight == 0.0 and box_weight == 0.0:
        raise ValueError(
            "Both agent_class_weight and agent_box_weight are zero. "
            "This disables meaningful Hungarian matching and agent "
            "detection supervision."
        )

    return class_weight, box_weight


def compute_wote_loss(
    targets,
    predictions,
    config,
    current_epoch=0,
) -> torch.Tensor:
    loss_dict = {}
    # offset regression
    traj_offset_loss = compute_traj_offset_loss(predictions, targets, config)
    loss_dict['traj_offset_loss'] = traj_offset_loss * config.traj_offset_loss_weight

    # offset reward
    trajectory_anchors = predictions["trajectory_anchors"]
    imitation_rewards = predictions["trajectory_offset_rewards"]
    offset_im_reward_loss = compute_im_reward_loss(targets, imitation_rewards, trajectory_anchors)
    loss_dict['offset_im_reward_loss'] = offset_im_reward_loss * config.offset_im_reward_weight

    # im & sim rewards
    trajectory_anchors = predictions["trajectory_anchors"]
    imitation_rewards = predictions["im_rewards"]
    im_reward_loss = compute_im_reward_loss(targets, imitation_rewards, trajectory_anchors)

    sim_rewards = predictions["sim_rewards"]
    sim_reward_loss = compute_sim_reward_loss(targets, sim_rewards)

    loss_dict['im_reward_loss'] = im_reward_loss
    loss_dict['sim_reward_loss'] = sim_reward_loss

    # ------------------------------------------------------------------
    # Agent detection + motion supervision
    # ------------------------------------------------------------------
    use_agent_loss = getattr(
        config,
        "use_agent_loss",
        True,
    )

    if use_agent_loss:
        agent_class_weight, agent_box_weight = (
            _get_agent_loss_weights(config)
        )

        agent_diag = {}
        agent_cls_loss, agent_box_loss = compute_wote_agent_loss(
            targets["agent_states"],
            targets["agent_labels"],
            predictions["agent_states"],
            predictions["agent_labels"],
            config,
            diag=agent_diag,
        )

        # Read-only non-finite diagnostics surface through the same
        # loss_dict the lightning module logs to TensorBoard.
        for diag_key, diag_val in agent_diag.items():
            loss_dict[diag_key] = diag_val

        # Direct supervision for the agent decoder.
        loss_dict["agent_cls_loss"] = (
            agent_cls_loss
            * agent_class_weight
        )

        loss_dict["agent_box_loss"] = (
            agent_box_loss
            * agent_box_weight
        )

        # --------------------------------------------------------------
        # KiBEV: per-agent CTRV motion supervision
        # --------------------------------------------------------------
        use_agent_motion = getattr(
            config,
            "use_agent_motion",
            True,
        )

        if (
            use_agent_motion
            and "agent_motion_states" in predictions
        ):
            if "agent_motion_states" not in targets:
                raise KeyError(
                    "use_agent_motion=True but "
                    "'agent_motion_states' is missing from targets."
                )

            if "agent_motion_valid" not in targets:
                raise KeyError(
                    "use_agent_motion=True but "
                    "'agent_motion_valid' is missing from targets."
                )

            agent_motion_loss = compute_agent_motion_loss(
                targets["agent_states"],
                targets["agent_labels"],
                predictions["agent_states"],
                predictions["agent_labels"],
                predictions["agent_motion_states"],
                targets["agent_motion_states"],
                targets["agent_motion_valid"],
                config,
            )

            agent_motion_weight = float(
                getattr(
                    config,
                    "agent_motion_weight",
                    1.0,
                )
            )

            loss_dict["agent_motion_loss"] = (
                agent_motion_loss
                * agent_motion_weight
            )

    # use_agent_loss = config.use_agent_loss if hasattr(config, "use_agent_loss") else True
    # if use_agent_loss:
    #     agent_cls_loss, agent_box_loss = compute_wote_agent_loss(
    #                                         targets["agent_states"],
    #                                         targets["agent_labels"],
    #                                         predictions["agent_states"],
    #                                         predictions["agent_labels"],
    #                                         config,
    #                                         )
    #     agent_class_weight = config.agent_class_weight if hasattr(config, "agent_class_weight") else 0.0
    #     agent_box_weight = config.agent_box_weight if hasattr(config, "agent_box_weight") else 0.0

    #     loss_dict['agent_cls_loss'] = agent_cls_loss * agent_class_weight
    #     loss_dict['agent_box_loss'] = agent_box_loss * agent_box_weight

        # KiBEV: per-agent motion loss (forward speed, yaw rate)
        # use_agent_motion = config.use_agent_motion if hasattr(config, "use_agent_motion") else True
        # if (
        #     use_agent_motion
        #     and "agent_motion_states" in predictions
        # ):
        #     agent_motion_loss = compute_agent_motion_loss(
        #         targets["agent_states"],
        #         targets["agent_labels"],
        #         predictions["agent_states"],
        #         predictions["agent_labels"],
        #         predictions["agent_motion_states"],
        #         targets["agent_motion_states"],
        #         targets["agent_motion_valid"],
        #         config,
        #     )

        #     agent_motion_weight = (
        #         config.agent_motion_weight
        #         if hasattr(config, "agent_motion_weight")
        #         else 1.0
        #     )

        #     loss_dict["agent_motion_loss"] = (
        #         agent_motion_loss
        #         * agent_motion_weight
        #     )
        # if use_agent_motion and "agent_motion_states" in predictions:
        #     agent_motion_loss = compute_agent_motion_loss(
        #         targets["agent_states"],
        #         targets["agent_labels"],
        #         predictions["agent_states"],
        #         predictions["agent_labels"],
        #         predictions["agent_motion_states"],
        #         targets["agent_motion_states"],
        #         config,
        #     )
        #     agent_motion_weight = config.agent_motion_weight if hasattr(config, "agent_motion_weight") else 1.0
        #     loss_dict['agent_motion_loss'] = agent_motion_loss * agent_motion_weight

    if config.use_map_loss:
        use_focal_loss_for_map = config.use_focal_loss_for_map if hasattr(config, 'use_focal_loss_for_map') else False
        focal_loss_alpha = config.focal_loss_alpha if hasattr(config, 'focal_loss_alpha') else 0.25
        focal_loss_gamma = config.focal_loss_gamma if hasattr(config, 'focal_loss_gamma') else 2.0
        focal_loss_fn = FocalLoss(alpha=focal_loss_alpha, gamma=focal_loss_gamma)
        map_loss = focal_loss_fn(predictions["bev_semantic_map"], targets["bev_semantic_map"].long())
        loss_dict['map_loss'] = map_loss * config.bev_semantic_weight

        # fut map
        bz, num_trajs, h, w = targets["fut_bev_semantic_map"].shape
        gt_fut_bev_semantic_map = targets["fut_bev_semantic_map"].reshape(bz * num_trajs, h, w)
        focal_loss_fn = FocalLoss(alpha=focal_loss_alpha, gamma=focal_loss_gamma)
        fut_map_loss = focal_loss_fn(predictions["fut_bev_semantic_map"], gt_fut_bev_semantic_map.long())
        loss_dict['fut_map_loss'] = fut_map_loss * config.fut_bev_semantic_weight

    
    if (
        getattr(config, "use_planning_feedback", False)
        and "feedback_fut_bev_semantic_map" in predictions
    ):
        logits = predictions["feedback_fut_bev_semantic_map"]
        selected_traj = predictions["feedback_trajectory"].detach()

        if "fut_bev_semantic_base" not in targets:
            raise KeyError(
                "Planning feedback requires 'fut_bev_semantic_base' "
                "from WoTE_targets.py"
            )

        base_target = targets["fut_bev_semantic_base"].to(
            device=logits.device
        ).long()

        feedback_target = add_planned_ego_to_future_target(
            base_target=base_target,
            trajectory=selected_traj,
            pixel_size=float(config.bev_pixel_size),
            ego_class=int(config.ego_box_map_idx),
            ego_length=4.0,
            ego_width=2.0,
        )

        spatial_weight = build_planning_corridor(
            trajectory=selected_traj,
            height=feedback_target.shape[-2],
            width=feedback_target.shape[-1],
            pixel_size=float(config.bev_pixel_size),
            sigma_m=float(
                getattr(config, "planning_corridor_sigma_m", 2.0)
            ),
            gain=float(
                getattr(config, "planning_corridor_gain", 2.0)
            ),
            samples_per_segment=int(
                getattr(config, "planning_corridor_samples", 4)
            ),
        ).to(
            device=logits.device,
            dtype=logits.dtype,
        )

        focal_none = FocalLoss(
            alpha=getattr(config, "focal_loss_alpha", 0.5),
            gamma=getattr(config, "focal_loss_gamma", 2.0),
            reduction="none",
        )
        pixel_loss = focal_none(
            logits,
            feedback_target,
        )

        feedback_loss = (
            pixel_loss * spatial_weight
        ).sum() / spatial_weight.sum().clamp_min(1.0)

        max_weight = float(config.planning_feedback_weight)
        start_epoch = int(getattr(config, "feedback_start_epoch", 0))
        ramp_epochs = int(getattr(config, "feedback_ramp_epochs", 0))

        if current_epoch < start_epoch:
            feedback_weight = 0.0
        elif ramp_epochs > 0:
            progress = min(
                1.0,
                (current_epoch - start_epoch + 1) / float(ramp_epochs),
            )
            feedback_weight = max_weight * progress
        else:
            feedback_weight = max_weight

        loss_dict["planning_feedback_loss"] = (
            feedback_loss * feedback_weight
        )

    return loss_dict

def compute_traj_offset_loss(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    config: Any
) -> torch.Tensor:
    """
    Computes the trajectory offset loss using a Winner-Take-All (WTA) strategy.

    Args:
        predictions (Dict[str, torch.Tensor]): Model predictions containing:
            - "trajectory_anchors": Tensor of shape (batch_size, 256, traj_dim)
            - "trajectory_offset": Tensor of shape (batch_size, 256, traj_dim)
        targets (Dict[str, torch.Tensor]): Ground truth data containing:
            - "trajectory": Tensor of shape (batch_size, traj_dim)
        config (Any): Configuration object with the following attributes:
            - use_traj_offset (bool): Whether to compute the trajectory offset loss.
            - traj_offset_loss_weight (float): Weight for the trajectory offset loss.

    Returns:
        torch.Tensor: Weighted trajectory offset loss. Returns zero tensor if `use_traj_offset` is False.
    """
    # Extract necessary tensors from predictions and targets
    trajectory_anchors = predictions["trajectory_anchors"]       # Shape: (batch_size, 256, traj_dim)
    predicted_offsets = predictions["trajectory_offset"]      # Shape: (batch_size, 256, traj_dim)
    gt_trajectories = targets["trajectory"].squeeze(1)     # Shape: (batch_size, traj_dim)

    bz = gt_trajectories.shape[0]
    num_trajs = trajectory_anchors.shape[0]
    gt_trajectories = gt_trajectories.reshape(bz, -1)
    predicted_offsets = predicted_offsets.reshape(bz, num_trajs, -1)
    trajectory_anchors = trajectory_anchors.unsqueeze(0).repeat(bz, 1, 1, 1).reshape(bz, num_trajs, -1)

    # Ensure that the batch sizes match
    batch_size, num_clusters, traj_dim = trajectory_anchors.shape
    assert gt_trajectories.shape == (batch_size, traj_dim), \
    f"Ground truth trajectories shape {gt_trajectories.shape} does not match expected {(batch_size, traj_dim)}"

    # Expand ground truth trajectories for broadcasting: (batch_size, 1, traj_dim)
    gt_expanded = gt_trajectories.unsqueeze(1)            # Shape: (batch_size, 1, traj_dim)

    # Compute L2 distances between each cluster center and the ground truth trajectory
    # Resulting shape: (batch_size, 256)
    distances = torch.norm(trajectory_anchors - gt_expanded, dim=2)  # Euclidean distance

    # Find the index of the closest cluster center for each sample in the batch
    # Shape: (batch_size,)
    min_indices = torch.argmin(distances, dim=1)            # Winner cluster index per sample

    # Create a batch index tensor for advanced indexing
    batch_indices = torch.arange(batch_size, device=trajectory_anchors.device)  # Shape: (batch_size,)

    # Gather the selected (winner) cluster centers based on min_indices
    # Shape: (batch_size, traj_dim)
    selected_trajectory_anchors = trajectory_anchors[batch_indices, min_indices]

    # Compute the ground truth offsets: gt_trajectory - selected_trajectory_anchor
    # Shape: (batch_size, traj_dim)
    gt_offsets = gt_trajectories - selected_trajectory_anchors

    # Gather the predicted offsets corresponding to the selected (winner) cluster centers
    # Shape: (batch_size, traj_dim)
    selected_predicted_offsets = predicted_offsets[batch_indices, min_indices]

    # Compute the L1 loss (Mean Absolute Error) between predicted offsets and ground truth offsets
    # Reduction is 'mean' to average over all samples and trajectory dimensions
    traj_offset_loss = F.l1_loss(selected_predicted_offsets, gt_offsets, reduction='mean')

    return traj_offset_loss

def compute_im_reward_loss(
    targets: Dict[str, torch.Tensor],
    prediction_rewards,
    trajectory_anchors,
) -> torch.Tensor:
    Bz = targets["trajectory"].shape[0]
    # Get target trajectory
    target_trajectory = targets["trajectory"][:, -1]  # the last frame
    target_trajectory = target_trajectory.reshape(Bz, -1).unsqueeze(1).float()

    # Calculate L2 distance between each of the 256 predefined trajectories and the target trajectory
    num_trajs = trajectory_anchors.shape[0]
    trajectory_anchors = trajectory_anchors.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory.device)
    l2_distances = torch.cdist(trajectory_anchors, target_trajectory, p=2)  # Shape: [batch_size, 256]
    l2_distances = l2_distances.squeeze(-1)

    # Apply softmax to L2 distances to get reward targets
    reward_targets = torch.softmax(-l2_distances, dim=-1)  # Shape: [batch_size, 256]

    # Compute loss using cross-entropy
    prediction_rewards = prediction_rewards.squeeze(-1).clamp(1e-6, 1 - 1e-6)
    im_reward_loss = -torch.sum(reward_targets * prediction_rewards.log()) / Bz

    return im_reward_loss

def compute_sim_reward_loss(
    targets: Dict[str, torch.Tensor],
    predicted_rewards: torch.Tensor,
) -> torch.Tensor:
    epsilon = 1e-6
    # Load precomputed target rewards
    batch_size = targets['sim_reward'].shape[0]
    target_rewards = targets['sim_reward'][:, -1] # the last frame

    # Compute loss using binary cross-entropy # 5 is the number of metrics
    sim_reward_loss = -torch.mean(
        target_rewards * (predicted_rewards + epsilon).log() + (1 - target_rewards) * (1 - predicted_rewards + epsilon).log()
    ) * 5

    return sim_reward_loss

# def _hungarian_match_agents(gt_states, gt_valid, pred_states, pred_logits, config):
#     """
#     Runs the Hungarian matching between ground-truth agents and predicted queries.
#     Returns the permutation indices for aligned tensors.

#     :return: ``matching`` list of ``(src_idx, tgt_idx)`` per batch element
#     """
#     ce_cost = _get_ce_cost(gt_valid, pred_logits)
#     l1_cost = _get_l1_cost(gt_states, pred_states, gt_valid)

#     agent_class_weight = config.agent_class_weight if hasattr(config, "agent_class_weight") else 0.0
#     agent_box_weight = config.agent_box_weight if hasattr(config, "agent_box_weight") else 0.0
#     cost = agent_class_weight * ce_cost + agent_box_weight * l1_cost
#     cost = cost.cpu()

#     indices = [linear_sum_assignment(c) for i, c in enumerate(cost)]
#     matching = [
#         (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
#         for i, j in indices
#     ]
#     return matching
def _hungarian_match_agents(
    gt_states,
    gt_valid,
    pred_states,
    pred_logits,
    config,
):
    """
    Hungarian matching between GT agents and predicted agent queries.

    Matching cost:
        C = lambda_cls * C_cls
          + lambda_box * C_box

    The same detection weights are also used by the final agent
    classification / box regression losses.
    """

    agent_class_weight, agent_box_weight = (
        _get_agent_loss_weights(config)
    )

    # [B, num_pred, num_gt]
    ce_cost = _get_ce_cost(
        gt_valid,
        pred_logits,
    )

    # Current implementation matches using x/y spatial distance.
    # [B, num_pred, num_gt]
    l1_cost = _get_l1_cost(
        gt_states,
        pred_states,
        gt_valid,
    )

    cost = (
        agent_class_weight * ce_cost
        + agent_box_weight * l1_cost
    )

    # Hungarian assignment is non-differentiable;
    # all matching costs are already detached inside the helpers.
    cost = (
        cost
        .detach()
        .float()
        .cpu()
    )

    # Fail early rather than silently producing a corrupted assignment.
    if not torch.isfinite(cost).all():
        raise FloatingPointError(
            "Non-finite Hungarian agent matching cost detected: "
            f"nan={torch.isnan(cost).sum().item()}, "
            f"inf={torch.isinf(cost).sum().item()}"
        )

    indices = [
        linear_sum_assignment(batch_cost.numpy())
        for batch_cost in cost
    ]

    matching = [
        (
            torch.as_tensor(
                src_idx,
                dtype=torch.int64,
            ),
            torch.as_tensor(
                tgt_idx,
                dtype=torch.int64,
            ),
        )
        for src_idx, tgt_idx in indices
    ]

    return matching



# def compute_wote_agent_loss(
#     gt_states,
#     gt_valid,
#     pred_states,
#     pred_logits,
#     config,
# ):
#     """
#     Hungarian matching loss for agent detection
#     :param targets: dictionary of name tensor pairings
#     :param predictions: dictionary of name tensor pairings
#     :param config: global Transfuser config
#     :return: detection loss
#     """

#     # gt_states, gt_valid = targets["agent_states"], targets["agent_labels"]
#     # pred_states, pred_logits = predictions["agent_states"], predictions["agent_labels"]

#     # visualize_agent_predictions(pred_states, gt_states, pred_logits, gt_valid)

#     # save constants
#     batch_dim, num_instances = pred_states.shape[:2]
#     num_gt_instances = gt_valid.sum()
#     num_gt_instances = num_gt_instances if num_gt_instances > 0 else num_gt_instances + 1

#     indices = _hungarian_match_agents(gt_states, gt_valid, pred_states, pred_logits, config)
#     idx = _get_src_permutation_idx(indices)
#     idx = (idx[0].to(pred_states.device), idx[1].to(pred_states.device))

#     pred_states_idx = pred_states[idx]
#     gt_states_idx = torch.cat([t[i] for t, (_, i) in zip(gt_states, indices)], dim=0).to(pred_states.device)

#     pred_valid_idx = pred_logits[idx]
#     gt_valid_idx = torch.cat([t[i] for t, (_, i) in zip(gt_valid, indices)], dim=0).float().to(pred_states.device)

#     l1_loss = F.l1_loss(pred_states_idx, gt_states_idx, reduction="none")
#     l1_loss = l1_loss.sum(-1) * gt_valid_idx
#     l1_loss = l1_loss.view(batch_dim, -1).sum() / num_gt_instances.to(pred_states.device)

#     ce_loss = F.binary_cross_entropy_with_logits(pred_valid_idx, gt_valid_idx, reduction="none")
#     ce_loss = ce_loss.view(batch_dim, -1).mean()

#     return ce_loss, l1_loss

def _write_agent_nonfinite_diag(diag, pred_logits, pred_states):
    """
    Record read-only non-finite diagnostics for the agent heads.

    Writes ``diag_``-prefixed keys into ``diag``. Each value is a float
    so the lightning module can log it to TensorBoard. This never raises
    and never changes the loss: non-finite inputs only cause the same
    downstream error they would have caused without this diagnostic.
    """
    try:
        vals = torch.cat(
            [
                pred_logits.reshape(-1).to(torch.float64),
                pred_states.to(torch.float64).reshape(-1),
            ]
        )
    except Exception:
        return

    if vals.numel() == 0:
        return

    diag["diag_agent_nonfinite_total"] = (
        float((~torch.isfinite(vals)).sum())
    )
    diag["diag_agent_peak_abs"] = float(
        vals[torch.isfinite(vals)].abs().max()
    ) if torch.isfinite(vals).any() else float("nan")

    # Logits head (unbounded linear output): this is the usual culprit
    # for ±inf leaking into the Hungarian CE cost.
    logits = pred_logits.reshape(-1).to(torch.float64)
    diag["diag_agent_logits_nan"] = float(torch.isnan(logits).sum())
    diag["diag_agent_logits_inf"] = float(torch.isinf(logits).sum())
    if torch.isfinite(logits).any():
        diag["diag_agent_logits_peak_abs"] = float(
            logits[torch.isfinite(logits)].abs().max()
        )
        diag["diag_agent_logits_mean_abs"] = float(
            logits[torch.isfinite(logits)].abs().mean()
        )

    # Box head [B, N, 5] per-dimension check.
    # Dim 0,1 = x/y (tanh-bounded), dim 2 = heading (tanh-bounded),
    # dim 3,4 = width/length (unbounded -> NaN-prone).
    flat = pred_states.reshape(-1, pred_states.shape[-1]).to(torch.float64)
    for dim in range(flat.shape[1]):
        dim_vals = flat[:, dim]
        key = f"diag_agent_states_dim{dim}"
        diag[f"{key}_nan"] = float(torch.isnan(dim_vals).sum())
        diag[f"{key}_inf"] = float(torch.isinf(dim_vals).sum())
        if torch.isfinite(dim_vals).any():
            diag[f"{key}_peak_abs"] = float(
                dim_vals[torch.isfinite(dim_vals)].abs().max()
            )


def compute_wote_agent_loss(
    gt_states,
    gt_valid,
    pred_states,
    pred_logits,
    config,
    diag=None,
):
    """
    Agent detection loss after Hungarian matching.

    Args:
        gt_states:
            [B, N, 5]
        gt_valid:
            [B, N]
        pred_states:
            [B, N, 5]
        pred_logits:
            [B, N]
        diag:
            Optional mutable dict. When provided, read-only non-finite
            diagnostics (NaN/Inf counts and peak magnitudes) are written
            back under ``diag_``-prefixed keys. Never modifies training
            behaviour; never raises.

    Returns:
        agent_cls_loss
        agent_box_loss
    """

    batch_size = pred_states.shape[0]

    # --------------------------------------------------------------
    # Read-only non-finite diagnostics.
    #
    # Decides WHICH head blows up: the unbounded logits head
    # (pred_logits) or the box head (pred_states), and for the box
    # head WHICH dimension (x/y/heading are tanh-bounded, width/length
    # and motion channels are not).
    # --------------------------------------------------------------
    if diag is not None:
        _write_agent_nonfinite_diag(diag, pred_logits, pred_states)

    indices = _hungarian_match_agents(
        gt_states,
        gt_valid,
        pred_states,
        pred_logits,
        config,
    )

    idx = _get_src_permutation_idx(indices)

    idx = (
        idx[0].to(pred_states.device),
        idx[1].to(pred_states.device),
    )

    # --------------------------------------------------------------
    # Gather matched predictions / GT
    # --------------------------------------------------------------
    pred_states_idx = pred_states[idx]
    pred_logits_idx = pred_logits[idx]

    gt_states_idx = torch.cat(
        [
            target[target_idx]
            for target, (_, target_idx)
            in zip(gt_states, indices)
        ],
        dim=0,
    ).to(
        device=pred_states.device,
        dtype=pred_states.dtype,
    )

    gt_valid_idx = torch.cat(
        [
            target[target_idx]
            for target, (_, target_idx)
            in zip(gt_valid, indices)
        ],
        dim=0,
    ).to(
        device=pred_states.device,
        dtype=pred_logits.dtype,
    )

    # --------------------------------------------------------------
    # Classification
    #
    # Every matched query receives positive / negative supervision.
    # --------------------------------------------------------------
    agent_cls_loss = F.binary_cross_entropy_with_logits(
        pred_logits_idx,
        gt_valid_idx,
        reduction="mean",
    )

    # --------------------------------------------------------------
    # Box regression
    #
    # Only valid GT agents contribute.
    # --------------------------------------------------------------
    box_element_loss = F.l1_loss(
        pred_states_idx,
        gt_states_idx,
        reduction="none",
    ).sum(dim=-1)

    valid_mask = gt_valid_idx.float()

    num_valid_agents = (
        valid_mask.sum()
        .clamp_min(1.0)
    )

    agent_box_loss = (
        box_element_loss
        * valid_mask
    ).sum() / num_valid_agents

    return (
        agent_cls_loss,
        agent_box_loss,
    )


# def compute_agent_motion_loss(
#     gt_states,
#     gt_valid,
#     pred_states,
#     pred_logits,
#     pred_motion,
#     gt_motion,
#     gt_motion_valid,
#     config,
# ):
#     """
#     Computes the per-agent CTRV motion loss (forward speed, yaw rate) using the
#     same Hungarian matching as the detection loss, so each predicted query is
#     compared against the ground-truth agent it was matched to.

#     :param gt_states: ground-truth agent boxes ``(batch, num_gt, 5)``
#     :param gt_valid: ground-truth valid mask ``(batch, num_gt)``
#     :param pred_states: predicted agent boxes ``(batch, num_agents, 5)``
#     :param pred_logits: predicted agent logits ``(batch, num_agents)``
#     :param pred_motion: predicted motion states ``(batch, num_agents, 2)``
#     :param gt_motion: ground-truth motion states ``(batch, num_agents, 2)``
#     :param config: config object
#     :return: scalar motion loss
#     """
#     indices = _hungarian_match_agents(gt_states, gt_valid, pred_states, pred_logits, config)
#     idx = _get_src_permutation_idx(indices)
#     idx = (idx[0].to(pred_motion.device), idx[1].to(pred_motion.device))

#     pred_motion_idx = pred_motion[idx]  # [num_matched, 2]
#     gt_motion_idx = torch.cat([t[i] for t, (_, i) in zip(gt_motion, indices)], dim=0).to(pred_motion.device)  # [num_matched, 2]

#     gt_valid_idx = torch.cat([t[i] for t, (_, i) in zip(gt_valid, indices)], dim=0).float().to(pred_motion.device)  # [num_matched]

#     motion_loss = F.smooth_l1_loss(pred_motion_idx, gt_motion_idx, reduction="none")
#     motion_loss = motion_loss.sum(-1) * gt_valid_idx
#     motion_loss = motion_loss.mean()

#     return motion_loss


def compute_agent_motion_loss(
    gt_states,
    gt_valid,
    pred_states,
    pred_logits,
    pred_motion,
    gt_motion,
    gt_motion_valid,
    config,
):
    """
    CTRV motion loss with:
      1. the same Hungarian assignment as agent detection;
      2. per-component validity for [v, omega];
      3. normalization only over valid supervised components.
    """

    indices = _hungarian_match_agents(
        gt_states,
        gt_valid,
        pred_states,
        pred_logits,
        config,
    )

    idx = _get_src_permutation_idx(indices)
    idx = (
        idx[0].to(pred_motion.device),
        idx[1].to(pred_motion.device),
    )

    pred_motion_idx = pred_motion[idx]

    gt_motion_idx = torch.cat(
        [
            target[target_idx]
            for target, (_, target_idx)
            in zip(gt_motion, indices)
        ],
        dim=0,
    ).to(
        device=pred_motion.device,
        dtype=pred_motion.dtype,
    )

    motion_valid_idx = torch.cat(
        [
            target[target_idx]
            for target, (_, target_idx)
            in zip(gt_motion_valid, indices)
        ],
        dim=0,
    ).to(
        device=pred_motion.device,
        dtype=pred_motion.dtype,
    )

    gt_agent_valid_idx = torch.cat(
        [
            target[target_idx]
            for target, (_, target_idx)
            in zip(gt_valid, indices)
        ],
        dim=0,
    ).to(
        device=pred_motion.device,
        dtype=pred_motion.dtype,
    )

    # A component is supervised only when:
    # 1. this is a real GT agent, AND
    # 2. that motion component has a reliable target.
    valid = (
        motion_valid_idx
        * gt_agent_valid_idx.unsqueeze(-1)
    )

    gt_motion_idx = gt_motion_idx.clone()

    gt_motion_idx[:, 0] = gt_motion_idx[:, 0].clamp(
        config.motion_speed_min,
        config.motion_speed_max,
    )

    gt_motion_idx[:, 1] = gt_motion_idx[:, 1].clamp(
        config.motion_omega_min,
        config.motion_omega_max,
    )


    scale = pred_motion_idx.new_tensor([
        (config.motion_speed_max - config.motion_speed_min) / 2.0,
        (config.motion_omega_max - config.motion_omega_min) / 2.0,
    ]).clamp_min(1e-6)

    pred_norm = pred_motion_idx / scale
    gt_norm = gt_motion_idx / scale

    element_loss = F.smooth_l1_loss(
        pred_norm,
        gt_norm,
        reduction="none",
    )

    weighted_loss = (
        element_loss
        * valid
    )

    denom = valid.sum().clamp_min(1.0)

    return weighted_loss.sum() / denom

@torch.no_grad()
def _get_ce_cost(gt_valid: torch.Tensor, pred_logits: torch.Tensor) -> torch.Tensor:
    """
    Function to calculate cross-entropy cost for cost matrix.
    :param gt_valid: tensor of binary ground-truth labels
    :param pred_logits: tensor of predicted logits of neural net
    :return: bce cost matrix as tensor
    """

    # NOTE: numerically stable BCE with logits
    # https://github.com/pytorch/pytorch/blob/c64e006fc399d528bb812ae589789d0365f3daf4/aten/src/ATen/native/Loss.cpp#L214
    gt_valid_expanded = gt_valid[:, :, None].detach().float()  # (b, n, 1)
    pred_logits_expanded = pred_logits[:, None, :].detach()  # (b, 1, n)

    max_val = torch.relu(-pred_logits_expanded)
    helper_term = max_val + torch.log(
        torch.exp(-max_val) + torch.exp(-pred_logits_expanded - max_val)
    )
    ce_cost = (1 - gt_valid_expanded) * pred_logits_expanded + helper_term  # (b, n, n)
    ce_cost = ce_cost.permute(0, 2, 1)

    return ce_cost


@torch.no_grad()
def _get_l1_cost(
    gt_states: torch.Tensor, pred_states: torch.Tensor, gt_valid: torch.Tensor
) -> torch.Tensor:
    """
    Function to calculate L1 cost for cost matrix.
    :param gt_states: tensor of ground-truth bounding boxes
    :param pred_states: tensor of predicted bounding boxes
    :param gt_valid: mask of binary ground-truth labels
    :return: l1 cost matrix as tensor
    """

    gt_states_expanded = gt_states[:, :, None, :2].detach()  # (b, n, 1, 2)
    pred_states_expanded = pred_states[:, None, :, :2].detach()  # (b, 1, n, 2)
    l1_cost = gt_valid[..., None].float() * (gt_states_expanded - pred_states_expanded).abs().sum(
        dim=-1
    )
    l1_cost = l1_cost.permute(0, 2, 1)
    return l1_cost


def _get_src_permutation_idx(indices):
    """
    Helper function to align indices after matching
    :param indices: matched indices
    :return: permuted indices
    """
    # permute predictions following indices
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean', epsilon=1e-6):
        """
        :param alpha: 类别权重, 可以是 float 或包含每个类别权重的 list (用于类别不均衡).
        :param gamma: 调节因子，控制焦点机制的强度.
        :param reduction: 'none', 'mean', 'sum', 控制输出损失的形式.
        :param epsilon: 防止 pt 过小导致数值不稳定的小常数.
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.epsilon = epsilon

    def forward(self, inputs, targets):
        # inputs: [batch_size, num_classes, ...]
        # targets: [batch_size, ...]

        # 计算普通交叉熵
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # 为了避免 pt 过小而导致数值不稳定，添加 epsilon
        pt = torch.exp(-ce_loss).clamp(min=self.epsilon)  # pt 是 log 的逆，等价于 softmax 输出中正确类别的概率

        # Focal Loss
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        # 如果指定了 alpha
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):  # 如果 alpha 是单一浮点数
                alpha_t = torch.full_like(targets, fill_value=self.alpha, dtype=torch.float32)
            else:  # 如果 alpha 是类别权重列表
                alpha_t = torch.tensor(self.alpha, dtype=torch.float32).to(inputs.device)[targets]
            focal_loss = alpha_t * focal_loss

        # 返回值根据 reduction 参数求和或者求平均
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss