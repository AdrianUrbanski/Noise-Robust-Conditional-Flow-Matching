import fiddle as fdl
from src.callbacks.fid import FIDCallback
from src.config.cifar_10.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import MultiplicativeGaussianCorruption

def build_config():
    config = get_base_config()
    config.data_module.corruption = fdl.Config(MultiplicativeGaussianCorruption, alpha=0.2)
    config.name = "stage1_cfm_cifar10_multiplicative_gaussian"
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "cifar10_multiplicative_gaussian", dataset_res=32))
    return config
