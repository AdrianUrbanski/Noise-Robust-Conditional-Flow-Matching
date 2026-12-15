from src.config.cifar_10.stage2.local_gaussian import build_config as get_stage2_config
from src.config.cifar_10.stage2_direct._common import to_direct


def build_config():
    # σ²=0.04 on a quarter of the pixels: RMS 0.04·√0.25.
    return to_direct(get_stage2_config(), direct_scale=0.02)
