from src.config.cifar_10.stage2.brown import build_config as get_stage2_config
from src.config.cifar_10.stage2_direct._common import to_direct


def build_config():
    # RMS of Σ·X₀ for σ=0.2 blurred noise is ≈0.117.
    return to_direct(get_stage2_config(), direct_scale=0.1)
