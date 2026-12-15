import fiddle as fdl
from src.config.lsun.stage_2_base_config import build_config as get_base_config
from src.datasets.corruption_modes import MultiplicativeGaussianCorruption
from src.utils.checkpoint import primary_checkpoint

# Set to the stage-1 run to correct (its directory name under logs/).
_PRIMARY_RUN_NAME: str | None = None

def build_config():
    config = get_base_config(noisy_stats_name="lsun_bedroom_multiplicative_gaussian")
    config.model.primary_ckpt_path = primary_checkpoint(_PRIMARY_RUN_NAME, "_PRIMARY_RUN_NAME in src/config/lsun/stage2/multiplicative_gaussian.py")
    corruption = fdl.Config(MultiplicativeGaussianCorruption, alpha=0.2)
    config.data_module.corruption = corruption
    config.model.corruption = corruption
    config.name = "stage2_lsun_mult_gauss_prox"
    return config
