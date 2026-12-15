import fiddle as fdl
from src.callbacks.fid import FIDCallback
from src.config.cifar_10.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import AdditiveBrownCorruption

def build_config():
    config = get_base_config()
    config.data_module.corruption = fdl.Config(
        AdditiveBrownCorruption, white_std=0.2, brown_std=0.2, brown_kernel_size=5, brown_blur_sigma=1.1
    )
    config.name = "stage1_cfm_cifar10_additive_brown"
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "cifar10_additive_brown", dataset_res=32))
    return config
