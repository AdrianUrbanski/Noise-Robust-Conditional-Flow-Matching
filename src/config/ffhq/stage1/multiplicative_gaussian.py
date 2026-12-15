import fiddle as fdl
from src.callbacks.fid import FIDCallback
from src.config.ffhq.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import MultiplicativeGaussianCorruption

def build_config():
    config = get_base_config()
    config.data_module.corruption = fdl.Config(MultiplicativeGaussianCorruption, alpha=0.2)
    config.name = "stage1_cfm_ffhq_multiplicative_gaussian"
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "ffhq_multiplicative_gaussian", dataset_res=128, gen_batch_size=32))
    return config
