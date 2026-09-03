"""
Planning-to-Perception feedback utilities.

This module is intentionally independent of the WoTE trajectory-ranking path.
It only builds:
  1) a planning-aware spatial weight map;
  2) a future semantic target whose ego box follows the selected planner output.

Coordinate convention follows WoTE_targets.py:
  - BEV rows: forward x, starting at x=0
  - BEV cols: lateral y, centered at W/2
  - pixel_size: meter / pixel
"""

import torch


def _bev_metric_grid(
    batch_size: int,
    height: int,
    width: int,
    pixel_size: float,
    device,
    dtype,
):
    x = (torch.arange(height, device=device, dtype=dtype) + 0.5) * pixel_size
    y = (
        torch.arange(width, device=device, dtype=dtype)
        - width / 2.0
        + 0.5
    ) * pixel_size
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    xx = xx.unsqueeze(0).expand(batch_size, -1, -1)
    yy = yy.unsqueeze(0).expand(batch_size, -1, -1)
    return xx, yy


def densify_trajectory(trajectory: torch.Tensor, samples_per_segment: int = 4):
    """
    trajectory: [B, T, >=2], in current-ego metric frame.
    Returns dense xy points [B, Td, 2].
    """
    xy = trajectory[..., :2]
    if xy.shape[1] <= 1 or samples_per_segment <= 1:
        return xy

    p0 = xy[:, :-1]
    p1 = xy[:, 1:]
    alpha = torch.linspace(
        0.0,
        1.0,
        samples_per_segment + 1,
        device=xy.device,
        dtype=xy.dtype,
    )[:-1]
    dense = p0[:, :, None, :] * (1.0 - alpha[None, None, :, None]) + \
            p1[:, :, None, :] * alpha[None, None, :, None]
    dense = dense.reshape(xy.shape[0], -1, 2)
    return torch.cat([dense, xy[:, -1:, :]], dim=1)


@torch.no_grad()
def build_planning_corridor(
    trajectory: torch.Tensor,
    height: int,
    width: int,
    pixel_size: float,
    sigma_m: float = 2.0,
    gain: float = 2.0,
    samples_per_segment: int = 4,
):
    """
    Soft planning corridor.

    Returns W in [1, 1+gain], shape [B,H,W].
    The global background still receives supervision; pixels close to the
    selected planner trajectory receive larger weights.
    """
    trajectory = trajectory.detach()
    dense_xy = densify_trajectory(trajectory, samples_per_segment)
    bsz = trajectory.shape[0]

    xx, yy = _bev_metric_grid(
        bsz, height, width, pixel_size,
        trajectory.device, trajectory.dtype
    )

    dx = xx[:, None] - dense_xy[:, :, 0, None, None]
    dy = yy[:, None] - dense_xy[:, :, 1, None, None]
    min_d2 = (dx.square() + dy.square()).amin(dim=1)

    sigma2 = max(float(sigma_m) ** 2, 1e-6)
    corridor = torch.exp(-0.5 * min_d2 / sigma2)
    return 1.0 + float(gain) * corridor


@torch.no_grad()
def add_planned_ego_to_future_target(
    base_target: torch.Tensor,
    trajectory: torch.Tensor,
    pixel_size: float,
    ego_class: int = 7,
    ego_length: float = 4.0,
    ego_width: float = 2.0,
):
    """
    Add the selected planner trajectory's final ego footprint to the future
    semantic target.

    base_target: [B,H,W], future observation represented in current ego frame,
                 WITHOUT the synthetic ego box.
    trajectory:  [B,T,3], selected refined planner trajectory, detached.
    """
    target = base_target.clone().long()
    trajectory = trajectory.detach().to(device=target.device)
    bsz, height, width = target.shape

    xx, yy = _bev_metric_grid(
        bsz, height, width, pixel_size,
        target.device, trajectory.dtype
    )

    pose = trajectory[:, -1, :3]
    px = pose[:, 0, None, None]
    py = pose[:, 1, None, None]
    yaw = pose[:, 2, None, None]

    dx = xx - px
    dy = yy - py
    c = torch.cos(yaw)
    s = torch.sin(yaw)

    longitudinal = c * dx + s * dy
    lateral = -s * dx + c * dy

    mask = (
        longitudinal.abs() <= ego_length / 2.0
    ) & (
        lateral.abs() <= ego_width / 2.0
    )

    target[mask] = int(ego_class)
    return target