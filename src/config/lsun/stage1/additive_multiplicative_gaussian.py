import fiddle as fdl
from src.callbacks.fid import FIDCallback
from src.config.lsun.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import AdditiveMulitiplicativeGaussianCorruption

def build_config():
    config = get_base_config()
    config.data_module.corruption = fdl.Config(
        AdditiveMulitiplicativeGaussianCorruption, additive_std=0.2, alpha=0.2
    )
    config.name = "stage1_cfm_lsun_additive_multiplicative_gaussian"
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "lsun_bedroom_additive_multiplicative_gaussian", dataset_res=128, gen_batch_size=32))
    return config
