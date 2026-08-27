"""Differentiable Kinematic Future BEV (physics anchor ``B_{t+k}^{kin,i}``).

KiBEV constrains the predicted future BEV with a physics prior that is *known*
exactly - the ego's own motion. Under a static-world assumption the only thing
that changes between ``t`` and ``t+k`` is the ego itself, so the kinematic
anchor is the current BEV re-projected into the ego frame at ``t+k``.

Two forms are provided:

1. **Future-ego-frame re-projection** (:func:`warp_bev_to_pose`,
   :func:`kinematic_future_bev_from_ctrv`): the whole current BEV is re-projected
   into the ego frame at ``t+k``. This is the "pure" CTRV-only anchor,
   differentiable w.r.t. both the BEV feature and the ego CTRV state.

2. **Current-frame ego relocation** (:func:`relocate_ego_in_bev`): the static
   world is kept fixed in the current ego frame and only the ego token is moved
   to its future pose. This matches how the existing ``fut_bev_semantic_map``
   target is rendered (future annotations transformed back into the current ego
   frame with the future ego box placed at the trajectory anchor), so it is the
   form the model integration uses and leaves the surrounding supervision logic
   untouched.

Both are differentiable end-to-end: gradients flow to the BEV encoder through
the feature itself. The dynamic residue (what the static assumption gets wrong,
e.g. other moving agents) is learned separately as ``Delta B_{t+k}^i``.

Coordinate convention matches ``WoTEModel.inject_ego_feat_to_bev_map`` and the
BEV semantic segmentation head:
    * grid row ``h`` = forward axis, physical ``x in [0, x_range]`` metres
    * grid col ``w`` = lateral axis, physical ``y in [-y_range/2, +y_range/2]``
      with the origin at the centre column ``W / 2``

The default extents (``x_range = 32`` forward, ``y_range = 64`` lateral) are
exactly those used by the existing injection code.
"""

import torch
import torch.nn.functional as F

from navsim.agents.WoTE.WoTE_kinematics import ctrv_rollout

# default BEV physical extents in metres (matches the model's injection helper)
X_RANGE = 32.0
Y_RANGE = 64.0

def _corner_valid(
    h: torch.Tensor,
    w: torch.Tensor,
    H: int,
    W: int,
) -> torch.Tensor:
    return (
        (h >= 0)
        & (h < H)
        & (w >= 0)
        & (w < W)
    )


def _point_to_pixel(x: torch.Tensor, y: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """
    Maps physical ``(x, y)`` points in the current-ego frame to continuous BEV
    pixel indices ``(h, w)`` using the same convention as the ego injection helper
    (``row = forward``, ``col = lateral``, origin at column ``W / 2``).

    :param x: ``(...,)`` forward distance in metres.
    :param y: ``(...,)`` lateral distance in metres.
    :param H: BEV height in cells (forward axis).
    :param W: BEV width in cells (lateral axis).
    :return: ``(..., 2)`` continuous pixel indices ``(h, w)``.
    """
    h = x * (H / X_RANGE)
    w = y * (W / Y_RANGE) + (W / 2.0)
    return torch.stack([h, w], dim=-1)


def _bev_grid(target_H: int, target_W: int, device, dtype) -> torch.Tensor:
    """
    Builds the physical coordinates (forward, lateral) of each pixel of a BEV
    grid whose origin is at the ego position.

    Returns ``(X, Y)`` each of shape ``[target_H, target_W]``.
    """
    h_idx = torch.arange(target_H, device=device, dtype=dtype)
    w_idx = torch.arange(target_W, device=device, dtype=dtype)
    hh, ww = torch.meshgrid(h_idx, w_idx, indexing="ij")  # each [H, W]

    x = hh * (X_RANGE / target_H)                      # forward, metres
    y = (ww - target_W / 2.0) * (Y_RANGE / target_W)   # lateral, metres
    return x, y


def warp_bev_to_pose(
    bev_feature: torch.Tensor,
    ego_pose: torch.Tensor,
    out_H: int = None,
    out_W: int = None,
) -> torch.Tensor:
    """
    Re-projects a BEV feature map from the current ego frame into a target ego
    frame given the target ego pose in the current ego frame.

    :param bev_feature: ``(B, C, H, W)`` current-ego-frame BEV features.
    :param ego_pose: ``(B, 3)`` = ``(x, y, theta)`` of the target ego frame in
        the current ego frame (metres, metres, radians). ``theta`` follows the
        CTRV heading convention (positive = left turn).
    :param out_H, out_W: optional output grid size (default = input size).
    :return: ``(B, C, out_H, out_W)`` BEV in the target ego frame. Output pixels
        whose source lies outside the input grid are zero-filled.
    """
    B, C, H, W = bev_feature.shape
    out_H = out_H or H
    out_W = out_W or W
    device = bev_feature.device
    dtype = bev_feature.dtype

    x = ego_pose[..., 0].view(B, 1, 1)
    y = ego_pose[..., 1].view(B, 1, 1)
    cos_t = ego_pose[..., 2].cos().view(B, 1, 1)
    sin_t = ego_pose[..., 2].sin().view(B, 1, 1)

    x_fut, y_fut = _bev_grid(out_H, out_W, device, dtype)  # [out_H, out_W]
    x_fut = x_fut[None, :, :]
    y_fut = y_fut[None, :, :]

    # target-ego-frame -> current-ego-frame (inverse of the frame change)
    x_cur = x + cos_t * x_fut - sin_t * y_fut
    y_cur = y + sin_t * x_fut + cos_t * y_fut

    # physical -> continuous grid indices of the current BEV
    h_cur = x_cur * (H / X_RANGE)
    w_cur = y_cur * (W / Y_RANGE) + (W / 2.0)

    norm_h = 2.0 * h_cur / (H - 1) - 1.0
    norm_w = 2.0 * w_cur / (W - 1) - 1.0

    grid = torch.stack([norm_w, norm_h], dim=-1)  # [B, out_H, out_W, 2]
    return F.grid_sample(
        bev_feature,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


# def relocate_ego_in_bev(
#     bev_feature: torch.Tensor,
#     ego_feat: torch.Tensor,
#     ego_pose: torch.Tensor,
#     clear_origin: bool = True,
# ) -> torch.Tensor:
#     """
#     Current-frame kinematic prior: keep the static world fixed, move the ego
#     token from the grid centre to its future pose.

#     The original ego footprint at the origin (forward ``x=0``, lateral ``y=0``,
#     i.e. grid ``(0, W/2)``) is cleared first (the default) so a relocated ego
#     does not linger at the centre. Pass ``clear_origin=False`` when ``bev_feature``
#     does not carry an explicit ego token at the centre (e.g. the raw encoder BEV),
#     so the static content is preserved and the ego token is only *added* at
#     ``ego_pose``.

#     :param bev_feature: ``(B, C, H, W)`` current-ego-frame BEV.
#     :param ego_feat: ``(B, C)`` ego feature token.
#     :param ego_pose: ``(B, 3)`` = ``(x, y, theta)`` future ego pose in the
#         current ego frame.
#     :param clear_origin: whether to zero the centre footprint before splatting.
#     :return: ``(B, C, H, W)`` static world with the ego token at ``ego_pose``.

#     Differentiable w.r.t. ``bev_feature`` and ``ego_feat`` (the relocated token
#     is a bilinear re-splat), so future-BEV gradients reach the BEV encoder. The
#     splat coordinates enter through integer indices, so gradients do not flow to
#     ``ego_pose``; treating the ego motion as a known (detached) prior is
#     intentional - the residual network learns the dynamic correction on top and
#     the CTRV ego state itself is a physics constant, not a trainable quantity.
#     """
#     B, C, H, W = bev_feature.shape
#     device = bev_feature.device

#     x = ego_pose[..., 0]
#     y = ego_pose[..., 1]
#     px = x * (H / X_RANGE)                 # continuous forward pixel
#     py = y * (W / Y_RANGE) + W / 2.0       # continuous lateral pixel

#     out = bev_feature.clone()
#     if clear_origin:
#         out[:, :, 0, int(W / 2.0)] = 0.0

#     # bilinear 4-corner splat of the ego token at the future pose. The corner
#     # weights are differentiable functions of the pose, so gradients flow from
#     # the future BEV back to the ego CTRV state through ``ego_pose``.
#     h0 = px.floor().long()
#     w0 = py.floor().long()
#     h1 = (h0 + 1)
#     w1 = (w0 + 1)
#     dh = (px - px.floor()).unsqueeze(-1)   # (B, 1)
#     dw = (py - py.floor()).unsqueeze(-1)   # (B, 1)

#     corners_h = torch.stack([h0, h0, h1, h1], dim=1)   # (B, 4)
#     corners_w = torch.stack([w0, w1, w0, w1], dim=1)   # (B, 4)
#     weights = torch.stack(
#         [(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw],
#         dim=1,
#     ).squeeze(-1)                                      # (B, 4)

#     corners_h = corners_h.clamp(0, H - 1)
#     corners_w = corners_w.clamp(0, W - 1)

#     b_idx = torch.arange(B, device=device).view(B, 1).repeat(1, 4).reshape(-1)  # (B*4,)
#     c_idx = torch.arange(C, device=device).view(1, C).repeat(B * 4, 1)          # (B*4, C)
#     linear = (
#         b_idx.unsqueeze(1) * C * H * W
#         + c_idx * H * W
#         + corners_h.reshape(-1).unsqueeze(1) * W
#         + corners_w.reshape(-1).unsqueeze(1)
#     )                                            # (B*4, C)
#     contrib = ego_feat[b_idx] * weights.reshape(-1, 1)   # (B*4, C)

#     flat = out.reshape(-1)
#     flat.index_add_(0, linear.reshape(-1), contrib.reshape(-1).to(flat.dtype))
#     return flat.view(B, C, H, W)


def relocate_ego_in_bev(
    bev_feature: torch.Tensor,
    ego_feat: torch.Tensor,
    ego_pose: torch.Tensor,
    clear_origin: bool = True,
) -> torch.Tensor:
    """
    Keep world in current ego frame and relocate ego token.

    If future ego pose is outside the BEV, the token is discarded instead of
    being clamped onto the boundary.
    """
    B, C, H, W = bev_feature.shape

    if ego_feat.dim() == 3:
        assert ego_feat.shape[1] == 1
        ego_feat = ego_feat[:, 0]

    assert ego_feat.shape == (B, C)
    assert ego_pose.shape[0] == B

    out = bev_feature.clone()

    if clear_origin:
        origin_h = 0
        origin_w = int(W / 2.0)
        out[:, :, origin_h, origin_w] = 0.0

    ego_px = _point_to_pixel(
        ego_pose[..., 0],
        ego_pose[..., 1],
        H,
        W,
    ).unsqueeze(1)  # [B,1,2]

    ego_features = ego_feat.unsqueeze(1)  # [B,1,C]

    return splat_features_at(
        out,
        ego_px,
        ego_features,
    )



def kinematic_future_bev(bev_feature, poses, out_H=None, out_W=None) -> torch.Tensor:
    """
    Rolls the kinematic anchor forward over a set of future ego poses in the
    future-ego-frame re-projection form.

    :param bev_feature: ``(B, C, H, W)`` current-ego-frame BEV features.
    :param poses: ``(B, T, 3)`` = ``(x, y, theta)`` of the ego at each future
        time, in the current ego frame.
    :return: ``(B, T, C, out_H, out_W)`` kinematic future BEV.

    Each batch element's BEV is warped with that element's ego pose sequence;
    ``poses`` whose batch size is a broadcastable factor of ``B`` (e.g. ``1``)
    is expanded to ``B``.
    """
    B, C, H, W = bev_feature.shape
    PB, T, _ = poses.shape
    if PB != B:
        assert PB == 1, f"pose batch {PB} not broadcastable to feature batch {B}"
        poses = poses.expand(B, T, 3)

    warped_list = [
        warp_bev_to_pose(bev_feature, poses[:, t], out_H, out_W)  # [B, C, H', W']
        for t in range(T)
    ]
    return torch.stack(warped_list, dim=1)  # [B, T, C, H', W']


def kinematic_future_bev_from_ctrv(
    bev_feature: torch.Tensor,
    ctrv_init: torch.Tensor,
    time_offsets: torch.Tensor,
    out_H: int = None,
    out_W: int = None,
) -> torch.Tensor:
    """
    Builds the CTRV kinematic future BEV directly from an ego CTRV state.

    Convenience wrapper: evaluates the CTRV rollout to obtain future ego poses
    and re-projects the current BEV into each of them.

    :param bev_feature: ``(B, C, H, W)`` current-ego-frame BEV features.
    :param ctrv_init: ``(B, 5)`` = ``(x, y, heading, v, omega)`` ego state.
    :param time_offsets: ``(T,)`` non-negative time offsets in seconds.
    :return: ``(B, T, C, out_H, out_W)`` kinematic future BEV.
    """
    poses = ctrv_rollout(ctrv_init, time_offsets)  # (B, T, 3)
    return kinematic_future_bev(bev_feature, poses, out_H, out_W)


# ---------------------------------------------------------------------------
# Surrounding-agent propagation (kin_bev = static world + dynamic agents)
# ---------------------------------------------------------------------------

# def sample_bev_at(
#     bev_feature: torch.Tensor,
#     points: torch.Tensor,
# ) -> torch.Tensor:
#     """
#     Bilinearly samples a feature vector at each supplyer point.

#     :param bev_feature: ``(B, C, H, W)`` current-ego-frame BEV features.
#     :param points: ``(B, J, 2)`` continuous pixel indices ``(h, w)``.
#     :return: ``(B, J, C)`` sampled features.
#     """
#     B, C, H, W = bev_feature.shape
#     J = points.shape[1]
#     device = bev_feature.device

#     h = points[..., 0].clamp(0, H - 1).float()
#     w = points[..., 1].clamp(0, W - 1).float()
#     h0 = h.floor().long()
#     w0 = w.floor().long()
#     h1 = torch.clamp(h0 + 1, 0, H - 1)
#     w1 = torch.clamp(w0 + 1, 0, W - 1)

#     dh = (h - h0.float()).unsqueeze(-1)  # (B, J, 1)
#     dw = (w - w0.float()).unsqueeze(-1)  # (B, J, 1)

#     # Flatten the BEV and index by linear offset so the per-channel gather does
#     # not depend on ``J == C`` (in the model J = num_bounding_boxes = 30 while
#     # C = bev_features_channels = 256).  Each corner is indexed independently.
#     flat = bev_feature.reshape(-1)
#     b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, J, C)  # (B,J,C)
#     c_idx = torch.arange(C, device=device).view(1, 1, C).expand(B, J, C)  # (B,J,C)

#     def _gather(hh, ww):
#         linear = b_idx * C * H * W + c_idx * H * W + hh.unsqueeze(-1) * W + ww.unsqueeze(-1)
#         return flat[linear.reshape(-1)].reshape(B, J, C)

#     v00 = _gather(h0, w0)
#     v01 = _gather(h0, w1)
#     v10 = _gather(h1, w0)
#     v11 = _gather(h1, w1)

#     return (
#         v00 * (1 - dh) * (1 - dw)
#         + v01 * (1 - dh) * dw
#         + v10 * dh * (1 - dw)
#         + v11 * dh * dw
#     )

def sample_bev_at(
    bev_feature: torch.Tensor,
    points: torch.Tensor,
) -> torch.Tensor:
    """
    Bilinear BEV sampling with zero padding outside the BEV.

    Args:
        bev_feature: [B, C, H, W]
        points: [B, J, 2], continuous pixel coordinates (h, w)

    Returns:
        [B, J, C]

    IMPORTANT:
        Out-of-BEV points are zero padded instead of clamped onto
        the BEV boundary.
    """
    B, C, H, W = bev_feature.shape
    J = points.shape[1]
    device = bev_feature.device

    h = points[..., 0].float()
    w = points[..., 1].float()

    finite = torch.isfinite(h) & torch.isfinite(w)

    h = torch.where(
        finite,
        h,
        torch.zeros_like(h),
    )
    w = torch.where(
        finite,
        w,
        torch.zeros_like(w),
    )

    h0_raw = torch.floor(h).long()
    w0_raw = torch.floor(w).long()

    h1_raw = h0_raw + 1
    w1_raw = w0_raw + 1

    dh = (
        h - h0_raw.to(h.dtype)
    ).unsqueeze(-1)

    dw = (
        w - w0_raw.to(w.dtype)
    ).unsqueeze(-1)

    valid00 = _corner_valid(h0_raw, w0_raw, H, W) & finite
    valid01 = _corner_valid(h0_raw, w1_raw, H, W) & finite
    valid10 = _corner_valid(h1_raw, w0_raw, H, W) & finite
    valid11 = _corner_valid(h1_raw, w1_raw, H, W) & finite

    # valid00 = _corner_valid(
    #     h0_raw, w0_raw, H, W
    # )
    # valid01 = _corner_valid(
    #     h0_raw, w1_raw, H, W
    # )
    # valid10 = _corner_valid(
    #     h1_raw, w0_raw, H, W
    # )
    # valid11 = _corner_valid(
    #     h1_raw, w1_raw, H, W
    # )

    # Clamp only for memory-safe indexing.
    # Invalid corners are zeroed afterwards.
    h0 = h0_raw.clamp(0, H - 1)
    w0 = w0_raw.clamp(0, W - 1)
    h1 = h1_raw.clamp(0, H - 1)
    w1 = w1_raw.clamp(0, W - 1)

    flat = bev_feature.reshape(-1)

    b_idx = (
        torch.arange(
            B,
            device=device,
        )
        .view(B, 1, 1)
        .expand(B, J, C)
    )

    c_idx = (
        torch.arange(
            C,
            device=device,
        )
        .view(1, 1, C)
        .expand(B, J, C)
    )

    def _gather(hh, ww, valid):
        linear = (
            b_idx * C * H * W
            + c_idx * H * W
            + hh.unsqueeze(-1) * W
            + ww.unsqueeze(-1)
        )

        values = flat[
            linear.reshape(-1)
        ].reshape(B, J, C)

        return (
            values
            * valid.unsqueeze(-1).to(
                values.dtype
            )
        )

    v00 = _gather(
        h0, w0, valid00
    )
    v01 = _gather(
        h0, w1, valid01
    )
    v10 = _gather(
        h1, w0, valid10
    )
    v11 = _gather(
        h1, w1, valid11
    )

    return (
        v00 * (1.0 - dh) * (1.0 - dw)
        + v01 * (1.0 - dh) * dw
        + v10 * dh * (1.0 - dw)
        + v11 * dh * dw
    )


# def splat_features_at(
#     bev_feature: torch.Tensor,
#     points: torch.Tensor,
#     features: torch.Tensor,
# ) -> torch.Tensor:
#     """
#     Bilinearly splats a feature vector at each supplier point into the BEV.

#     :param bev_feature: ``(B, C, H, W)`` output BEV (cloned and modified).
#     :param points: ``(B, J, 2)`` continuous pixel indices ``(h, w)``.
#     :param features: ``(B, J, C)`` per-point feature vectors.
#     :return: ``(B, C, H, W)`` BEV with ``features`` splatted at ``points``.

#     Differentiable w.r.t. ``bev_feature`` and ``features``; ``points`` enter
#     through integer indices so no gradient flows to the agent pose (the CTRV
#     state is a known physics constant).
#     """
#     B, C, H, W = bev_feature.shape
#     J = points.shape[1]
#     device = bev_feature.device

#     h = points[..., 0].clamp(0, H - 1).float()
#     w = points[..., 1].clamp(0, W - 1).float()
#     h0 = h.floor().long()
#     w0 = w.floor().long()
#     h1 = torch.clamp(h0 + 1, 0, H - 1)
#     w1 = torch.clamp(w0 + 1, 0, W - 1)

#     dh = (h - h0.float()).unsqueeze(-1)  # (B, J, 1)
#     dw = (w - w0.float()).unsqueeze(-1)  # (B, J, 1)

#     bb = torch.arange(B, device=device).view(B, 1).expand(B, J).reshape(-1)  # (B*J,)
#     feats_flat = features.reshape(B * J, C)  # (B*J, C)
#     c_idx = torch.arange(C, device=device).view(1, C).expand(B * J, C)  # (B*J, C)

#     out = bev_feature.clone()

#     def _scatter(hh, ww, wgt):
#         linear = (
#             bb.unsqueeze(1) * C * H * W
#             + c_idx * H * W
#             + hh.reshape(-1).unsqueeze(1) * W
#             + ww.reshape(-1).unsqueeze(1)
#         )  # (B*J, C)
#         contrib = feats_flat * wgt.reshape(B * J, 1)  # (B*J, C)
#         flat = out.reshape(-1)
#         flat.index_add_(0, linear.reshape(-1), contrib.reshape(-1).to(flat.dtype))

#     _scatter(h0, w0, (1 - dh) * (1 - dw))
#     _scatter(h0, w1, (1 - dh) * dw)
#     _scatter(h1, w0, dh * (1 - dw))
#     _scatter(h1, w1, dh * dw)

#     return out

def splat_features_at(
    bev_feature: torch.Tensor,
    points: torch.Tensor,
    features: torch.Tensor,
) -> torch.Tensor:
    """
    Bilinear feature splatting with zero contribution outside BEV.

    Args:
        bev_feature:
            [B, C, H, W]
        points:
            [B, J, 2], continuous pixel coordinates (h, w)
        features:
            [B, J, C]

    Returns:
        [B, C, H, W]

    Out-of-range corners are discarded, NOT clamped onto the edge.
    """
    B, C, H, W = bev_feature.shape
    J = points.shape[1]
    device = bev_feature.device

    h = points[..., 0].float()
    w = points[..., 1].float()

    finite = torch.isfinite(h) & torch.isfinite(w)

    h = torch.where(
        finite,
        h,
        torch.zeros_like(h),
    )
    w = torch.where(
        finite,
        w,
        torch.zeros_like(w),
    )

    h0_raw = torch.floor(h).long()
    w0_raw = torch.floor(w).long()

    h1_raw = h0_raw + 1
    w1_raw = w0_raw + 1

    dh = h - h0_raw.to(h.dtype)
    dw = w - w0_raw.to(w.dtype)

    valid00 = _corner_valid(h0_raw, w0_raw, H, W) & finite
    valid01 = _corner_valid(h0_raw, w1_raw, H, W) & finite
    valid10 = _corner_valid(h1_raw, w0_raw, H, W) & finite
    valid11 = _corner_valid(h1_raw, w1_raw, H, W) & finite

    # valid00 = _corner_valid(
    #     h0_raw, w0_raw, H, W
    # )
    # valid01 = _corner_valid(
    #     h0_raw, w1_raw, H, W
    # )
    # valid10 = _corner_valid(
    #     h1_raw, w0_raw, H, W
    # )
    # valid11 = _corner_valid(
    #     h1_raw, w1_raw, H, W
    # )

    h0 = h0_raw.clamp(0, H - 1)
    w0 = w0_raw.clamp(0, W - 1)
    h1 = h1_raw.clamp(0, H - 1)
    w1 = w1_raw.clamp(0, W - 1)

    out = bev_feature.clone()

    bb = (
        torch.arange(
            B,
            device=device,
        )
        .view(B, 1)
        .expand(B, J)
        .reshape(-1)
    )

    c_idx = (
        torch.arange(
            C,
            device=device,
        )
        .view(1, C)
        .expand(B * J, C)
    )

    feats_flat = features.reshape(
        B * J,
        C,
    )

    def _scatter(
        hh,
        ww,
        weight,
        valid,
    ):
        linear = (
            bb.unsqueeze(1) * C * H * W
            + c_idx * H * W
            + hh.reshape(-1).unsqueeze(1) * W
            + ww.reshape(-1).unsqueeze(1)
        )

        weight = (
            weight
            * valid.to(weight.dtype)
        )

        contrib = (
            feats_flat
            * weight.reshape(
                B * J,
                1,
            )
        )

        flat = out.reshape(-1)

        flat.index_add_(
            0,
            linear.reshape(-1),
            contrib.reshape(-1).to(
                flat.dtype
            ),
        )

    _scatter(
        h0,
        w0,
        (1.0 - dh) * (1.0 - dw),
        valid00,
    )
    _scatter(
        h0,
        w1,
        (1.0 - dh) * dw,
        valid01,
    )
    _scatter(
        h1,
        w0,
        dh * (1.0 - dw),
        valid10,
    )
    _scatter(
        h1,
        w1,
        dh * dw,
        valid11,
    )

    return out



# def _agent_mask(points: torch.Tensor, H: int, W: int) -> torch.Tensor:
#     """
#     Builds a soft agent footprint mask covering the supplied agent positions.

#     :param points: ``(B, J, 2)`` continuous pixel indices ``(h, w)``.
#     :return: ``(B, 1, H, W)`` soft mask in ``[0, 1]`` (overlapping agents are
#         clipped so the static BEV never gets over-subtracted).
#     """
#     B = points.shape[0]
#     J = points.shape[1]
#     ones = torch.ones(B, J, 1, device=points.device, dtype=points.dtype)
#     mask = splat_features_at(torch.zeros(B, 1, H, W, device=points.device, dtype=points.dtype), points, ones)
#     return mask.clamp(0.0, 1.0)

def _agent_mask(
    points: torch.Tensor,
    H: int,
    W: int,
    confidence: torch.Tensor = None,
) -> torch.Tensor:
    """
    Build confidence-weighted soft agent mask.

    Args:
        points:
            [B, J, 2]
        confidence:
            [B, J], probabilities in [0,1].

    Returns:
        [B, 1, H, W]
    """
    B, J, _ = points.shape

    if confidence is None:
        confidence = torch.ones(
            B,
            J,
            device=points.device,
            dtype=points.dtype,
        )
    else:
        confidence = confidence.to(
            device=points.device,
            dtype=points.dtype,
        )

    mask_features = confidence.unsqueeze(-1)

    mask = splat_features_at(
        torch.zeros(
            B,
            1,
            H,
            W,
            device=points.device,
            dtype=points.dtype,
        ),
        points,
        mask_features,
    )

    return mask.clamp(
        min=0.0,
        max=1.0,
    )


# def build_surrounding_agent_bev(
#     cur_bev_img: torch.Tensor,
#     agent_states: torch.Tensor,
#     agent_motion_states: torch.Tensor,
#     time_offset: float,
#     agent_conf: torch.Tensor = None,
# ) -> torch.Tensor:
#     """
#     Trajectory-independent part of the KiBEV kinematic anchor, computed once at
#     the batch level: the static world with the surrounding-agent footprints
#     removed, plus the surrounding agents re-splatted at their CTRV-projected
#     future positions. The ego token is left untouched (still at the grid centre,
#     where ``relocate_ego_in_bev`` later clears it).

#     This is what makes the 256-x duplication in ``WoTEModel.extract_reward_feature``
#     removable: nothing here depends on the candidate trajectory, so it is computed
#     ``[B, C, H, W]`` once and shared across all ``num_traj`` candidates.

#     :param cur_bev_img: ``(B, C, H, W)`` current-ego-frame BEV (ego at origin).
#     :param agent_states: ``(B, J, 5)`` = ``(x, y, heading, l, w)`` current agent
#         boxes in the current ego frame.
#     :param agent_motion_states: ``(B, J, 2)`` = ``(v, omega)`` per-agent CTRV
#         motion.
#     :param time_offset: seconds to propagate the surrounding agents forward.
#     :param agent_conf: ``(B, J)`` optional per-agent confidence in ``[0, 1]``
#         (soft-weighting of each agent feature before it is re-splatted).
#     :return: ``(B, C, H, W)`` static world with the agents moved to their future
#         positions. The ego token at the grid centre still needs relocation.
#     """
#     B, C, H, W = cur_bev_img.shape
#     device = cur_bev_img.device

#     # current agent pixel positions (forward x, lateral y -> (h, w))
#     cur_px = _point_to_pixel(agent_states[..., 0], agent_states[..., 1], H, W)  # (B, J, 2)

#     # sample each agent's feature from the current BEV
#     agent_feat = sample_bev_at(cur_bev_img, cur_px)  # (B, J, C)
#     if agent_conf is not None:
#         agent_feat = agent_feat * agent_conf.unsqueeze(-1)  # f_j' = p_j * f_j

#     # remove the agent footprints from the static world
#     mask = _agent_mask(cur_px, H, W)  # (B, 1, H, W)
#     static_bev = cur_bev_img * (1.0 - mask)

#     # future agent positions via CTRV rollout
#     ctrv_init = torch.cat(
#         [agent_states[..., :3], agent_motion_states], dim=-1
#     )  # (B, J, 5) = (x, y, heading, v, omega)
#     time_offsets = torch.tensor([time_offset], device=device, dtype=cur_bev_img.dtype)
#     fut_poses = ctrv_rollout(ctrv_init, time_offsets)  # (B, J, 1, 3)
#     fut_px = _point_to_pixel(fut_poses[..., 0, 0], fut_poses[..., 0, 1], H, W)  # (B, J, 2)

#     # re-splat the (confidence-weighted) agent features at their future positions
#     return splat_features_at(static_bev, fut_px, agent_feat)


def build_surrounding_agent_bev(
    cur_bev_img: torch.Tensor,
    agent_states: torch.Tensor,
    agent_motion_states: torch.Tensor,
    time_offset: float,
    agent_conf: torch.Tensor = None,
) -> torch.Tensor:
    """
    Build surrounding-agent kinematic future BEV.

    The SAME soft presence probability is used for:
      1. removing the current dynamic feature;
      2. re-splatting the dynamic feature at CTRV future position.

    Therefore a low-confidence false positive cannot erase a full BEV cell.
    """
    B, C, H, W = cur_bev_img.shape
    device = cur_bev_img.device

    if agent_conf is None:
        agent_conf = torch.ones(
            agent_states.shape[:2],
            device=device,
            dtype=cur_bev_img.dtype,
        )
    else:
        agent_conf = agent_conf.to(
            device=device,
            dtype=cur_bev_img.dtype,
        )

    # Current agent positions.
    cur_px = _point_to_pixel(
        agent_states[..., 0],
        agent_states[..., 1],
        H,
        W,
    )

    # Sample agent-associated local BEV features.
    # Out-of-BEV queries automatically return zero.
    agent_feat = sample_bev_at(
        cur_bev_img,
        cur_px,
    )

    # Soft presence probability.
    weighted_agent_feat = (
        agent_feat
        * agent_conf.unsqueeze(-1)
    )

    # IMPORTANT:
    # removal uses exactly the same confidence.
    cur_agent_mask = _agent_mask(
        cur_px,
        H,
        W,
        confidence=agent_conf,
    )

    static_bev = (
        cur_bev_img
        * (1.0 - cur_agent_mask)
    )

    # CTRV state:
    # (x, y, heading, v, omega)
    ctrv_init = torch.cat(
        [
            agent_states[..., :3],
            agent_motion_states,
        ],
        dim=-1,
    )

    time_offsets = torch.tensor(
        [time_offset],
        device=device,
        dtype=cur_bev_img.dtype,
    )

    fut_poses = ctrv_rollout(
        ctrv_init,
        time_offsets,
    )

    fut_px = _point_to_pixel(
        fut_poses[..., 0, 0],
        fut_poses[..., 0, 1],
        H,
        W,
    )

    # Out-of-BEV future positions contribute zero.
    future_bev = splat_features_at(
        static_bev,
        fut_px,
        weighted_agent_feat,
    )

    return future_bev



def build_kinematic_future_bev(
    cur_bev_img: torch.Tensor,
    ego_token: torch.Tensor,
    ego_fut_pose: torch.Tensor,
    agent_states: torch.Tensor,
    agent_motion_states: torch.Tensor,
    time_offset: float,
    agent_conf: torch.Tensor = None,
    relocate: bool = True,
    num_traj: int = 1,
) -> torch.Tensor:
    """
    Corrected KiBEV kinematic anchor: ``kin_bev`` built from (a) the static world
    with the surrounding-agent footprints removed, (b) the surrounding agents
    re-splatted at their CTRV-projected future positions, and (c) the ego token
    relocated to the *currently-evaluated* ego trajectory's future pose.

    This is the world-transition (non-ego) part so the ego future pose is not
    derived from a CTRV of the ego itself - it is taken directly from the
    candidate trajectory being scored.

    With the default ``relocate=True`` the input is a single batch
    ``(B, C, H, W)`` / ``(B, C)`` / ``(B, 3)`` as in the original call, and the
    relocation is applied in place.

    With ``relocate=False`` the surrounding-agent part is computed once at the
    batch level and *broadcast* to ``[B, num_traj, C, H, W]`` so the caller can
    apply the per-trajectory ego relocation afterwards (this is the shared
    fast path used by ``WoTEModel.extract_reward_feature``, which scores
    ``num_traj`` candidates against the same static world). In this mode
    ``ego_token`` may be ``(B, C)`` or ``(B, 1, C)`` and ``ego_fut_pose`` may be
    ``(B, 3)`` or ``(B, 1, 3)``; the broadcast is handled by the caller.

    :param cur_bev_img: ``(B, C, H, W)`` current-ego-frame BEV (ego at origin).
        (single batch, not expanded over trajectories)
    :param ego_token: ``(B, C)`` ego feature token.
    :param ego_fut_pose: ``(B, 3)`` = ``(x, y, heading)`` future ego pose in the
        current ego frame, taken from the currently-evaluated trajectory.
    :param agent_states: ``(B, J, 5)`` = ``(x, y, heading, l, w)`` current agent
        boxes in the current ego frame.
    :param agent_motion_states: ``(B, J, 2)`` = ``(v, omega)`` per-agent CTRV
        motion.
    :param time_offset: seconds to propagate the surrounding agents forward.
    :param agent_conf: ``(B, J)`` optional per-agent confidence in ``[0, 1]``
        (soft-weighting of each agent feature before it is re-splatted).
    :param relocate: whether to apply the ego relocation (default True). Set
        ``False`` to obtain the shared ``[B, num_traj, C, H, W]`` static-world +
        re-splatted-agents anchor for per-trajectory relocation by the caller.
    :param num_traj: number of candidate trajectories; only used when
        ``relocate=False`` (the shared result is broadcast to this size).
    :return: ``(B, C, H, W)`` when ``relocate=True``, else
        ``(B, num_traj, C, H, W)`` kinematic future BEV.
    """
    dynamic_bev = build_surrounding_agent_bev(
        cur_bev_img,
        agent_states,
        agent_motion_states,
        time_offset,
        agent_conf,
    )  # (B, C, H, W)

    if not relocate:
        return dynamic_bev.unsqueeze(1).expand(-1, num_traj, -1, -1, -1)  # [B, num_traj, C, H, W]

    # relocate the ego token to the currently-evaluated trajectory's future pose
    return relocate_ego_in_bev(dynamic_bev, ego_token, ego_fut_pose, clear_origin=True)


def relocate_ego_per_traj(
    dynamic_bev: torch.Tensor,
    ego_token: torch.Tensor,
    ego_fut_poses: torch.Tensor,
) -> torch.Tensor:
    """
    Ego relocation applied per candidate trajectory over a shared static-world +
    re-splatted-agents BEV.

    :param dynamic_bev: ``(B, num_traj, C, H, W)`` shared world-transition anchor
        (from :func:`build_kinematic_future_bev` with ``relocate=False``).
    :param ego_token: ``(B*num_traj, C)`` (flat), ``(B, num_traj, C)``, or
        ``(B, C)`` (shared across trajectories).
    :param ego_fut_poses: ``(B*num_traj, 3)`` (flat) or ``(B, num_traj, 3)``
        future ego poses in the current ego frame, one per candidate trajectory.
    :return: ``(B, num_traj, C, H, W)`` kinematic future BEV with each ego token
        relocated to its own candidate pose.
    """
    B, num_traj, C, H, W = dynamic_bev.shape
    device = dynamic_bev.device

    if ego_token.dim() == 2:
        if ego_token.shape[0] == B:  # (B, C) -> shared across trajectories
            ego_token = ego_token.unsqueeze(1).expand(B, num_traj, C)
        else:  # (B*num_traj, C) -> flat, split per trajectory
            ego_token = ego_token.reshape(B, num_traj, C)

    if ego_fut_poses.dim() == 2:
        if ego_fut_poses.shape[0] == B:  # (B, 3) -> shared across trajectories
            ego_fut_poses = ego_fut_poses.unsqueeze(1).expand(B, num_traj, 3)
        else:  # (B*num_traj, 3) -> flat, split per trajectory
            ego_fut_poses = ego_fut_poses.reshape(B, num_traj, 3)

    outs = []
    for j in range(num_traj):
        outs.append(
            relocate_ego_in_bev(
                dynamic_bev[:, j],
                ego_token[:, j],
                ego_fut_poses[:, j],
                clear_origin=True,
            )
        )
    return torch.stack(outs, dim=1)  # (B, num_traj, C, H, W)
