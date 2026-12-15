import fiddle as fdl

from src.config.cifar_10.stage_2_base_config import build_config as get_base_config
from src.datasets.corruption_modes import BrownCorruption
from src.utils.checkpoint import require_run_name

# Set to the stage-1 run to correct (its directory name under logs/).
_PRIMARY_RUN_NAME: str | None = None

def build_config():
    config = get_base_config(noisy_stats_name="cifar10_brown")
    config.model.primary_run_name = require_run_name(_PRIMARY_RUN_NAME, "_PRIMARY_RUN_NAME in src/config/cifar_10/stage2/brown.py")
    corruption = fdl.Config(BrownCorruption, std=0.2, brown_kernel_size=5, brown_blur_sigma=1.1)
    config.data_module.corruption = corruption
    config.model.corruption = corruption
    config.name = "stage2_cifar10_brown_prox"
    return config
