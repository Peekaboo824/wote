"""KiBEV training config.

Re-exports the default ``WoTEConfig`` (which already carries the residual world
model settings: ``use_residual_bev=True`` and ``num_fut_timestep=2``) so that
``run_wote.sh`` can reference ``navsim.agents.WoTE.configs.kibev.WoTEConfig``
without duplicating the configuration.
"""
from navsim.agents.WoTE.configs.default import WoTEConfig  # noqa: F401
