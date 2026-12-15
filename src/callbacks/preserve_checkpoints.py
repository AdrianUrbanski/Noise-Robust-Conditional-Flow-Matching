from pathlib import Path

import lightning as L


class PreserveCheckpoints(L.Callback):
    """Keep explicitly requested results outside the rotating checkpoint set."""

    run_dir_relative = True  # `output_dir` is a sub-directory of the run (see src.utils.trainer.bind_run_dir)

    def __init__(self, output_dir, steps, prefix="stage2"):
        self.output_dir = Path(output_dir)
        self.steps = set(steps)
        self.prefix = prefix

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step in self.steps:
            # Lightning's checkpoint operation must be entered by all DDP ranks.
            trainer.save_checkpoint(self.output_dir / f"{self.prefix}-step={trainer.global_step:08d}.ckpt")
