"""Turn a Stage 2 config into its direct-regression counterpart (no κ / δ).

Primary run, corruption, schedule and FID monitor are inherited, so the pair
differs only in the auxiliary objective and the aux_net's single output head.
"""

import fiddle as fdl


def to_direct(config: fdl.Config, direct_scale: float) -> fdl.Config:
    """``direct_scale``: c in g = c·F, about the RMS of Σ·X₀ for the corruption."""
    config.model.aux_loss_type = "direct"
    config.model.direct_scale = direct_scale
    config.model.aux_net.two_head = False
    config.name = config.name.replace("stage2_", "stage2_direct_", 1)
    return config
