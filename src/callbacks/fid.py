"""FIDCallback — computes FID periodically during training using clean-fid."""

from typing import Literal

import lightning as L
import numpy as np
import torch
from cleanfid import fid

from src.utils.image import normalize_to_uint8


class FIDCallback(L.Callback):
    """Computes FID every `every_n_steps` training steps using clean-fid.

    Real-data statistics must be pre-registered with clean-fid via:
        cleanfid.fid.make_custom_stats(dataset_name, path_to_images, mode=mode)

    Generation uses a fixed RNG seed (via torch.random.fork_rng) so that FID
    values are comparable across training steps without perturbing training RNG.
    """

    def __init__(
        self,
        dataset_name: str,
        dataset_res: int = 32,
        every_n_steps: int = 5_000,
        num_images: int = 5_000,
        num_generation_steps: int = 50,
        gen_batch_size: int = 128,
        solver: Literal['euler', 'heun'] = 'euler',
        sampler: Literal['default_sampler', 'anchored_sampler'] = 'default_sampler',
        mode: str = "legacy_tensorflow",
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.dataset_res = dataset_res
        self.every_n_steps = every_n_steps
        self.num_images = num_images
        self.num_generation_steps = num_generation_steps
        self.gen_batch_size = gen_batch_size
        self.solver = solver
        self.sampler = sampler
        self.mode = mode
        # Running minimum FID. W&B's run summary keeps the *last* logged value of
        # a metric, not its minimum, so we log this alongside "fid" to surface the
        # true best. Persisted across resume via state_dict/load_state_dict.
        self._best_fid = float("inf")

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        assert fid.test_stats_exists(self.dataset_name, self.mode), (
            f"clean-fid: custom stats '{self.dataset_name}' (mode='{self.mode}') "
            f"not registered. Run cleanfid.fid.make_custom_stats() first."
        )

    def _make_gen_fn(self, pl_module: L.LightningModule):
        timesteps = np.linspace(0, 0.9999, self.num_generation_steps + 1)

        def gen_fn(z_batch: torch.Tensor) -> torch.Tensor:
            bs = z_batch.shape[0]
            imgs = pl_module.generate(
                batch_size=bs,
                timesteps=timesteps,
                solver=self.solver,
                sampler=self.sampler,
            )  # (bs, C, H, W) in [-1, 1]
            # clean-fid iterates the batch and calls .cpu().numpy().transpose(1,2,0)
            # on each item, so return (bs, C, H, W) uint8 tensor in [0, 255]
            return normalize_to_uint8(imgs)

        return gen_fn

    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if step % self.every_n_steps != 0 or step == 0:
            return

        device = pl_module.device
        gen_fn = self._make_gen_fn(pl_module)

        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(42)
            if device.type == "cuda":
                torch.cuda.manual_seed(42)

            fid_score = fid.compute_fid(
                gen=gen_fn,
                dataset_name=self.dataset_name,
                dataset_res=self.dataset_res,
                dataset_split="custom",
                mode=self.mode,
                num_gen=self.num_images,
                batch_size=self.gen_batch_size,
                device=device,
                verbose=False,
                use_dataparallel=False,
            )

        fid_score = float(fid_score)
        self._best_fid = min(self._best_fid, fid_score)

        pl_module.log("fid", fid_score, prog_bar=True, logger=False)
        trainer.logger.log_metrics({"fid": fid_score, "best_fid": self._best_fid}, step=step)

    def state_dict(self) -> dict:
        return {"best_fid": self._best_fid}

    def load_state_dict(self, state_dict: dict) -> None:
        self._best_fid = state_dict.get("best_fid", float("inf"))


class ProximalFIDCallback(FIDCallback):
    """Proximal FID (Zhang et al., ICLR 2026) for models that generate *clean* images.

    Every ``every_n_steps`` steps one fixed-seed batch of ``num_images`` samples is
    generated and scored twice:

    - ``prox_fid``: samples re-corrupted with the training corruption
      (``pl_module.corruption``, per image with a fixed seed) against the *noisy*
      training-set stats ``noisy_stats_name``. Needs only noisy data, so it is the
      model-selection metric: monitor it in ``ModelCheckpoint`` / early stopping.
    - ``fid``: the same clean samples against the clean stats ``dataset_name``
      (oracle, for reporting only).

    Register the noisy stats with the training config's corruption:

        python scripts/evaluation/compute_fid_stats.py <noisy_stats_name> \\
            --corruption_config <stage-1 config .py>

    Both stats are stored through ``normalize_to_uint8`` (clamp to [-1, 1], 8-bit),
    and the re-corrupted samples go through the same mapping.
    """

    def __init__(self, noisy_stats_name: str, dataset_name: str, **kwargs):
        if not dataset_name:
            raise ValueError("ProximalFIDCallback: dataset_name (clean stats) is required; both fid and prox_fid are logged.")
        super().__init__(dataset_name, **kwargs)
        self.noisy_stats_name = noisy_stats_name
        self._best_prox_fid = float("inf")

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        for name in [self.noisy_stats_name] + ([self.dataset_name] if self.dataset_name else []):
            assert fid.test_stats_exists(name, self.mode), (
                f"clean-fid: custom stats '{name}' (mode='{self.mode}') not registered. "
                f"Run scripts/evaluation/compute_fid_stats.py first."
            )
        assert getattr(pl_module, "corruption", None) is not None, (
            "ProximalFIDCallback needs pl_module.corruption to re-corrupt samples."
        )

    def _generate_all(self, pl_module: L.LightningModule) -> torch.Tensor:
        # clean-fid draws ceil(num_gen / batch_size) full batches and truncates the
        # features afterwards, so generate exactly that many images.
        # Unlike FIDCallback, keep the float samples: they are re-corrupted before the
        # 8-bit mapping, and the same samples are scored against both references.
        n_batches = -(-self.num_images // self.gen_batch_size)
        timesteps = np.linspace(0, 0.9999, self.num_generation_steps + 1)
        out = []
        for _ in range(n_batches):
            out.append(pl_module.generate(
                batch_size=self.gen_batch_size, timesteps=timesteps,
                solver=self.solver, sampler=self.sampler,
            ).float().cpu())
        return torch.cat(out)

    @staticmethod
    def _recorrupt(x: torch.Tensor, corruption) -> torch.Tensor:
        # Corruption modes act on single (C, H, W) images with a CPU generator.
        return torch.stack([corruption(img, seed=i) for i, img in enumerate(x)])

    def _score(self, images_u8: torch.Tensor, stats_name: str, device: torch.device) -> float:
        state = {"next": 0}

        def gen_fn(z_batch: torch.Tensor) -> torch.Tensor:
            bs = z_batch.shape[0]
            batch = images_u8[state["next"]:state["next"] + bs]
            state["next"] += bs
            return batch

        return float(fid.compute_fid(
            gen=gen_fn,
            dataset_name=stats_name,
            dataset_res=self.dataset_res,
            dataset_split="custom",
            mode=self.mode,
            num_gen=self.num_images,
            batch_size=self.gen_batch_size,
            device=device,
            verbose=False,
            use_dataparallel=False,
        ))

    def _to_u8(self, x: torch.Tensor) -> torch.Tensor:
        return normalize_to_uint8(x)

    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if step % self.every_n_steps != 0 or step == 0:
            return

        device = pl_module.device
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(42)
            if device.type == "cuda":
                torch.cuda.manual_seed(42)
            with torch.no_grad():
                samples = self._generate_all(pl_module)

        noisy = self._recorrupt(samples, pl_module.corruption)
        metrics = {"prox_fid": self._score(self._to_u8(noisy), self.noisy_stats_name, device)}
        if self.dataset_name:
            metrics["fid"] = self._score(self._to_u8(samples), self.dataset_name, device)

        self._best_prox_fid = min(self._best_prox_fid, metrics["prox_fid"])
        for k, v in metrics.items():
            pl_module.log(k, v, prog_bar=True, logger=False)
        if "fid" in metrics:
            self._best_fid = min(self._best_fid, metrics["fid"])
            metrics["best_fid"] = self._best_fid
        metrics["best_prox_fid"] = self._best_prox_fid
        trainer.logger.log_metrics(metrics, step=step)

    def state_dict(self) -> dict:
        return {**super().state_dict(), "best_prox_fid": self._best_prox_fid}

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self._best_prox_fid = state_dict.get("best_prox_fid", float("inf"))
