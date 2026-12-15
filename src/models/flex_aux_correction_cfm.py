"""FlexAuxCorrectionCFMModel — kept as an alias for checkpoint compatibility.

The t-handling flexibility (train_t_min / train_t_cutoff)
has been consolidated into AuxCorrectionCFMModel's ``fixed_t`` parameter.
This class is retained so that existing checkpoints and sweep configs that
reference FlexAuxCorrectionCFMModel can still be loaded.
"""

from src.models.aux_correction_cfm import AuxCorrectionCFMModel


class FlexAuxCorrectionCFMModel(AuxCorrectionCFMModel):
    pass
