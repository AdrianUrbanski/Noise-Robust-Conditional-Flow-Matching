from src.config.cifar_10.awgn.awgn_0_2 import build_config as build_base_config


def build_config():
    config = build_base_config()
    config.data_module.corruption.std = 0.05
    config.name = "cfm_cifar10_awgn_0_05"
    return config
