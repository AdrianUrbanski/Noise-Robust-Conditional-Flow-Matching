from src.config.cifar_10.stage2.multiplicative_gaussian import build_config as get_stage2_config
from src.config.cifar_10.stage2_direct._common import to_direct


def build_config():
    # RMS of α²u², u=(x+1)/2, over image pixels, α=0.2 (rough estimate from
    # approximate CIFAR-10 pixel moments, not measured on the data).
    return to_direct(get_stage2_config(), direct_scale=0.015)
