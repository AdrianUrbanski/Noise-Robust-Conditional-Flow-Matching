import fiddle as fdl
from src.callbacks.fid import FIDCallback
from src.config.cifar_10.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import LocalGaussianCorruption

def build_config():
    config = get_base_config()
    config.data_module.corruption = fdl.Config(LocalGaussianCorruption, std=0.2, patch_size=16)
    config.name = "stage1_cfm_cifar10_local_gaussian"
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "cifar10_local_gaussian", dataset_res=32))
    return config
