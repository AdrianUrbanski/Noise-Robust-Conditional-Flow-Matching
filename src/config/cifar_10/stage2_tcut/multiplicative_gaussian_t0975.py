from src.config.cifar_10.stage2.multiplicative_gaussian import build_config as get_stage2_config
from src.config.cifar_10.stage2_tcut._common import at_t_cutoff


def build_config():
    return at_t_cutoff(get_stage2_config(), 0.975)
