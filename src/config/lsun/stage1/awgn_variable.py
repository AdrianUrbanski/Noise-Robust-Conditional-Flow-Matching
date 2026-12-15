import fiddle as fdl
from src.callbacks.fid import FIDCallback
from src.config.lsun.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import AWGNVariableCorruption

def build_config():
    config = get_base_config()
    config.data_module.corruption = fdl.Config(AWGNVariableCorruption, std_min=0.04, std_max=0.4)
    config.name = "stage1_cfm_lsun_awgn_variable"
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "lsun_bedroom_awgn_variable", dataset_res=128, gen_batch_size=32))
    return config
