"""Differentiable CTRV (Constant Turn Rate and Velocity) rollout.

KiBEV builds the physics anchor ``B_{t+k}^{kin,i}`` by rolling the ego state
forward under a constant-turn-rate-and-velocity prior. This module exposes a
single, self-contained function that is differentiable end-to-end and shares no
state with the model, so it can be unit-tested in isolation.
"""

import torch

_OMEGA_EPS = 1e-6


# def _ctrv_pose_t(init_state: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#     """
#     Propagates a batch of CTRV states to a single absolute time ``t``.

#     The motion model uses a fixed (per-sample) forward speed ``v`` and yaw rate
#     ``omega``:

#         heading(t) = heading0 + omega * t
#         x(t)       = x0 + v/omega * (sin(heading0 + omega*t) - sin(heading0))
#         y(t)       = y0 - v/omega * (cos(heading0 + omega*t) - cos(heading0))

#     In the limit ``omega -> 0`` this degenerates to straight-line motion
#     ``x = x0 + v*t*cos(heading0)``, ``y = y0 + v*t*sin(heading0)``, which is used
#     for ``|omega| < eps`` to avoid the singular division.

#     :param init_state: tensor ``(..., 5)`` = ``(x, y, heading, v, omega)``.
#     :param t: absolute time in seconds, shape ``(...,)`` or scalar.
#     :return: tensor ``(..., 3)`` = ``(x, y, heading)`` at time ``t``.
#     """
#     x0 = init_state[..., 0]
#     y0 = init_state[..., 1]
#     heading0 = init_state[..., 2]
#     v = init_state[..., 3]
#     omega = init_state[..., 4]

#     # sign-preserving clamp so the general branch never divides by zero. In the
#     # |omega| < eps region the linear branch is selected, so this only affects the
#     # (masked-out) gradient of the general branch, preventing 0/0 NaNs.
#     omega_gen = torch.where(
#         omega >= 0,
#         omega.clamp(min=_OMEGA_EPS),
#         omega.clamp(max=-_OMEGA_EPS),
#     )

#     theta = heading0 + omega * t

#     # general (turning) branch
#     x_gen = x0 + v / omega_gen * (torch.sin(theta) - torch.sin(heading0))
#     y_gen = y0 - v / omega_gen * (torch.cos(theta) - torch.cos(heading0))

#     # straight-line degenerate branch (limit omega -> 0)
#     x_lin = x0 + v * t * torch.cos(heading0)
#     y_lin = y0 + v * t * torch.sin(heading0)

#     is_small = omega.abs() < _OMEGA_EPS
#     x = torch.where(is_small, x_lin, x_gen)
#     y = torch.where(is_small, y_lin, y_gen)

#     return torch.stack([x, y, theta], dim=-1)


def _ctrv_pose_t(
    init_state: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """
    Numerically stable differentiable CTRV.

    init_state[..., :] = [x, y, heading, v, omega]

    Uses the midpoint-sinc formulation to avoid explicit v / omega.
    CTRV arithmetic is performed in FP32 even under AMP.
    """

    input_dtype = init_state.dtype

    # CTRV is numerically sensitive. Always perform physics arithmetic in FP32.
    state = init_state.float()
    t = torch.as_tensor(
        t,
        device=init_state.device,
        dtype=torch.float32,
    )

    x0 = state[..., 0]
    y0 = state[..., 1]
    heading0 = state[..., 2]
    v = state[..., 3]
    omega = state[..., 4]

    alpha = 0.5 * omega * t

    # torch.sinc(z) = sin(pi*z) / (pi*z)
    # We need sin(alpha) / alpha.
    sinc_alpha = torch.sinc(alpha / torch.pi)

    travel = v * t * sinc_alpha
    mid_heading = heading0 + alpha

    x = x0 + travel * torch.cos(mid_heading)
    y = y0 + travel * torch.sin(mid_heading)
    heading = heading0 + omega * t

    out = torch.stack(
        [x, y, heading],
        dim=-1,
    )

    # Positions remain in a safe numerical range, so restoring dtype is fine.
    return out.to(input_dtype)



def ctrv_rollout(init_state: torch.Tensor, time_offsets: torch.Tensor) -> torch.Tensor:
    """
    Rolls a batch of CTRV states forward at a set of time offsets relative to t=0.

    All returned poses are in the same coordinate frame as ``init_state``: the
    position is relative to the initial position and the heading is the absolute
    heading (i.e. ``heading0 + omega * t``). This matches the ego local frame
    used by the WoTE BEV convention.

    :param init_state: tensor ``(..., 5)`` = ``(x, y, heading, v, omega)``.
    :param time_offsets: tensor ``(T,)`` of non-negative time offsets in seconds.
    :return: tensor ``(..., T, 3)`` of ``(x, y, heading)`` poses at each offset.
    """
    time_offsets = time_offsets.to(init_state.device)
    poses = torch.stack(
        [_ctrv_pose_t(init_state, t) for t in time_offsets],
        dim=-2,
    )
    return poses
