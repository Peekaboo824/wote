"""Learned residual dynamics predictor for KiBEV (``Delta B_{t+k}^i``).

KiBEV decomposes the predicted future BEV as a physics anchor plus a learned
residual:

    B_{t+k}^i = B_{t+k}^{kin,i} + Delta B_{t+k}^i

The anchor ``B_{t+k}^{kin,i}`` (see :mod:`WoTE_kinematic_bev`) encodes exactly
what a static-world, ego-motion-only prior predicts. This module predicts the
residual ``Delta B_{t+k}^i`` that the prior gets wrong: the motion of other
agents, map elements that change relevance, and any state not explainable by the
ego's own CTRV motion.

The predictor is a small per-timestep CNN conditioned on (a) the current BEV,
(b) the kinematic anchor for that future step, and (c) the trajectory embedding
``a^i`` of the candidate under evaluation.  The trajectory embedding is mapped to
a per-spatial-cell conditioning map ``Z^i in R^{C x H x W}`` that is concatenated
with ``B_t`` and ``B_{t+k}^{kin,i}`` before the mixing convolutions, so ``a^i``
influences *every* spatial cell of the residual (not just a per-channel scalar
gain).  The trajectory projection ``traj_proj`` and the final output conv are
both zero-initialised so that at the start of training ``Delta B = 0`` and
``B_hat = B^{kin}``.

The module is fully differentiable and holds no persistent state, so it can be
unit-tested in isolation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDynamicsPredictor(nn.Module):
    """
    Predicts a per-timestep BEV residual from the current BEV, the kinematic
    anchor, and the trajectory embedding of the candidate under evaluation.

    :param in_channels: feature channels of ``bev_cur`` / ``kin_bev`` / output.
    :param latent_dim: dimension of the trajectory embedding ``a^i``.
    :param hidden: hidden width of the mixing convolutions.
    """

    def __init__(self, in_channels: int, latent_dim: int = 0, hidden: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim

        # trajectory embedding a^i -> spatial conditioning map Z in R^{C x H x W}
        self.traj_proj = nn.Linear(latent_dim, in_channels)
        # zero-init so the conditioning map Z starts neutral; combined with the
        # zero-init out conv this makes Delta B == 0 at training start.
        nn.init.zeros_(self.traj_proj.weight)
        if self.traj_proj.bias is not None:
            nn.init.zeros_(self.traj_proj.bias)

        # concat(current, kinematic, trajectory-conditioning map) = 3C
        first_in = 2 * in_channels + in_channels
        self.mix = nn.Sequential(
            nn.Conv2d(first_in, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # final residual output conv, zero-initialised so Delta B ~= 0 at
        # training start (B_hat == B^{kin}).  traj_proj is also zeroed above,
        # so the residual is exactly 0 initially regardless of the mix convs.
        self.out = nn.Conv2d(hidden, in_channels, kernel_size=1)
        nn.init.zeros_(
            self.out.weight,
        )

        if self.out.bias is not None:
            nn.init.zeros_(
                self.out.bias
            )


    def forward(self, bev_cur, kin_bev, latent=None):
        """
        :param bev_cur: ``(B, C, H, W)`` current-ego-frame BEV features.
        :param kin_bev: ``(B, C, H, W)`` kinematic anchor for a single future
            step.
        :param latent: ``(B, D)`` trajectory embedding ``a^i`` of the candidate
            under evaluation.
        :return: ``(B, C, H, W)`` residual ``Delta B_{t+k}^i``.
        """
        assert latent is not None, "a trajectory embedding is required"

        # a^i -> C-channel vector, broadcast to a per-cell conditioning map
        z = self.traj_proj(latent)                    # (B, C)
        Z = z.view(*z.shape, 1, 1)                    # (B, C, 1, 1)
        Z = Z.expand(-1, -1, bev_cur.shape[-2], bev_cur.shape[-1])  # (B, C, H, W)

        x = torch.cat([bev_cur, kin_bev, Z], dim=1)   # (B, 3C, H, W)
        x = self.mix(x)                               # (B, hidden, H, W)

        return self.out(x)
