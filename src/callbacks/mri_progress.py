"""Machine-readable status file and readable log lines for detached MRI runs."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import lightning as L


class MRIProgress(L.Callback):
    """Write a small machine-readable status and readable detached-run log."""

    run_dir_relative = True  # `output_dir` is a sub-directory of the run (see src.utils.trainer.bind_run_dir)

    def __init__(self, output_dir, every_n_steps=25, stage=1):
        self.output_dir = Path(output_dir)
        self.every_n_steps = every_n_steps
        self.stage = stage
        self.started = time.monotonic()
        self.initial_step = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        first_step = self.initial_step is None
        if self.initial_step is None:
            self.initial_step = step - 1
        if not trainer.is_global_zero or (not first_step and step % self.every_n_steps):
            return
        loss = outputs['loss'] if isinstance(outputs, dict) else outputs
        status = {
            'updated_utc': datetime.now(timezone.utc).isoformat(),
            'stage': self.stage, 'global_step': step, 'max_steps': trainer.max_steps,
            'epoch': trainer.current_epoch, 'loss': float(loss.detach()),
            'lr': trainer.optimizers[0].param_groups[0]['lr'],
            'elapsed_seconds': time.monotonic() - self.started,
            'world_size': trainer.world_size,
            'batch_size_per_gpu': trainer.datamodule.batch_size,
            'train_slices': len(trainer.datamodule.train_dataset),
            'validation_slices': trainer.datamodule.manifest['val_slices'],
        }
        status['steps_per_second'] = (step-self.initial_step)/max(status['elapsed_seconds'], 1e-9)
        if "sigma" in batch:
            status["sigma_mean_batch"] = float(batch["sigma"].float().mean())
        status.update({key: float(value) for key, value in
                       getattr(pl_module, '_mri_numerics', {}).items()})
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.output_dir / 'status.tmp.json'
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(self.output_dir / 'status.json')
        print(f"MRI stage={self.stage} step={step} loss={status['loss']:.6f} lr={status['lr']:.3g} "
              f"slices={status['train_slices']}", flush=True)
