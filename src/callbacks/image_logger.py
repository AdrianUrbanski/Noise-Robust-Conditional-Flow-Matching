from typing import Literal

import lightning as L
import numpy as np
from lightning.pytorch.loggers import WandbLogger

from src.utils.image import to_grid


class WandbImageLoggerCallback(L.Callback):
    def __init__(
        self,
        every_n_steps: int = 5000,
        num_images: int = 16,
        num_steps: int = 50,
        solver: Literal['euler', 'heun'] = 'euler',
        sampler: Literal['default_sampler', 'anchored_sampler'] = 'default_sampler',
    ):
        super().__init__()
        self.every_n_steps = every_n_steps
        self.num_images = num_images
        self.num_steps = num_steps
        self.solver = solver
        self.sampler = sampler

    def _to_grid(self, images):
        return to_grid(images, nrow=int(self.num_images ** 0.5))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if not isinstance(trainer.logger, WandbLogger) or not trainer.is_global_zero:
            return

        if batch_idx == 0 and trainer.current_epoch == 0 and 'noisy' in batch:
            z = batch['noisy']
            grid = self._to_grid(z[: self.num_images])
            trainer.logger.log_image("data_samples", [grid])

        if step == 0 or step % self.every_n_steps != 0:
            return

        samples = pl_module.generate(
            batch_size=self.num_images,
            timesteps=np.linspace(0, 0.9999, self.num_steps + 1),
            solver=self.solver,
            sampler=self.sampler,
        )
        grid = self._to_grid(samples)
        trainer.logger.log_image("samples", [grid])
