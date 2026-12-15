"""Stage 2 oracle ablation for LSUN Bedroom setting I (Appendix D).

Starts from the unmodified Stage 2 config (same primary checkpoint, corruption,
schedule) and changes one thing: the signal-dependent covariance of the auxiliary
perturbation is evaluated at the clean image instead of the noisy observation.
"""

from src.config.lsun.stage2 import multiplicative_gaussian


def build_config():
    config = multiplicative_gaussian.build_config()
    config.model.aux_oracle_signal = True
    config.name = f"{config.name}_oracle"
    return config
