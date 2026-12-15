"""Stage 2 trained and sampled at a chosen cutoff.

The auxiliary heads are only trained at ``fixed_t``, so each cutoff is its own
run with ``fixed_t = sample_t_cutoff``. Primary run, corruption, schedule and FID
monitor are inherited from the matching ``stage2/<noise>.py``.
"""

import fiddle as fdl


def at_t_cutoff(config: fdl.Config, t_cutoff: float) -> fdl.Config:
    config.model.fixed_t = t_cutoff
    config.model.sample_t_cutoff = t_cutoff
    tag = f"t{t_cutoff:g}".replace(".", "")
    config.name = f"{config.name}_{tag}"
    return config
