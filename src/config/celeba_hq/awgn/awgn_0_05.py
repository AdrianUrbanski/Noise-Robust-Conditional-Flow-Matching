from src.config.celeba_hq.awgn.awgn_0_2 import build_config as build_base_config


def build_config():
    config = build_base_config()
    config.data_module.corruption.std = 0.05
    config.name = "cfm_celeba_hq_64_awgn_0_05"
    return config
