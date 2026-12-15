import fiddle as fdl
from src.callbacks.fid import FIDCallback
from src.config.lsun.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import BrownCorruption

def build_config():
    config = get_base_config()
    # 31×31 Gaussian blur kernel; sigma=5.0 gives kernel radius ≈ 3σ
    config.data_module.corruption = fdl.Config(BrownCorruption, std=0.2, brown_kernel_size=31, brown_blur_sigma=5.0)
    config.name = "stage1_cfm_lsun_brown"
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "lsun_bedroom_brown", dataset_res=128, gen_batch_size=32))
    return config
