import fiddle as fdl

from src.config.cifar_10.stage_2_base_config import build_config as get_base_config
from src.datasets.corruption_modes import MultiplicativeGaussianVariableCorruption
from src.utils.checkpoint import require_run_name

# Set to the stage-1 run to correct (its directory name under logs/).
_PRIMARY_RUN_NAME: str | None = None

def build_config():
    config = get_base_config(noisy_stats_name="cifar10_multiplicative_gaussian_variable")
    config.model.primary_run_name = require_run_name(_PRIMARY_RUN_NAME, "_PRIMARY_RUN_NAME in src/config/cifar_10/stage2/multiplicative_gaussian_variable.py")
    corruption = fdl.Config(
        MultiplicativeGaussianVariableCorruption, alpha_min=0.04, alpha_max=0.4
    )
    config.data_module.corruption = corruption
    config.model.corruption = corruption
    config.name = "stage2_cifar10_mult_gauss_var_prox"
    return config
