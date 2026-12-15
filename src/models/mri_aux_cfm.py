"""Conditional covariance-matched Gaussian correction for complex MRI.

The frozen primary represents the observed bridge conditioned on the measured
ZF image. The general Gaussian auxiliary objective perturbs only the bridge state;
the original ZF is concatenated unchanged at every network evaluation.
"""

from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from src.datasets.mri_oracle_covariance import (
    MRIOracleCovarianceCorruption, MRI_ORACLE_COVARIANCE_VERSION,
)
from src.datasets.mri_oracle_covariance_cache import oracle_primary_checkpoint_identity
from src.models.analytic_correction_cfm import _build_timesteps
from src.models.aux_correction_cfm import AuxCorrectionCFMModel


class MRIAuxCorrectionCFMModel(AuxCorrectionCFMModel):
    """Freeze stage-one EMA and train a two-head conditional correction net."""

    def __init__(self, model, aux_net, *, primary_ckpt_path,
                 expected_primary_step=300_000, oracle_covariance_cache_dir=None, **kwargs):
        self.expected_primary_step = expected_primary_step
        self.primary_checkpoint_info = None
        # Provenance of the metadata this run trains on: checked on resume and stored in checkpoints.
        self.oracle_metadata_identity = None
        if oracle_covariance_cache_dir is not None and primary_ckpt_path is not None:
            self.oracle_metadata_identity = {
                "cache_directory": str(Path(oracle_covariance_cache_dir).resolve()),
                "primary_checkpoint": oracle_primary_checkpoint_identity(primary_ckpt_path),
            }
        self._condition = None
        if primary_ckpt_path is None:
            raise ValueError("MRI stage two requires a stage-one EMA checkpoint")
        if not kwargs.get("primary_ema", True):
            raise ValueError("MRI stage two must initialize from stage-one EMA")
        if kwargs.get("primary_run_name") is not None:
            raise ValueError("Pass the explicit MRI checkpoint, not a remote run name")
        kwargs.setdefault("corruption", MRIOracleCovarianceCorruption())
        if not isinstance(kwargs["corruption"], MRIOracleCovarianceCorruption):
            raise ValueError("MRI stage two requires the precomputed per-slice PSD noise model")
        if kwargs.get("output_formula", "M*s+r") != "M*s+r":
            raise ValueError("MRI stage two uses the M*s+r correction")
        super().__init__(model, aux_net, primary_ckpt_path=primary_ckpt_path,
                         **kwargs)
        if not 0.0 < self.fixed_t < 1.0:
            raise ValueError("MRI auxiliary training requires 0 < fixed_t < 1")
        if not 0.0 < self.sample_t_cutoff < 1.0:
            raise ValueError("MRI endpoint sampling requires 0 < sample_t_cutoff < 1")
        self.model.eval()

    def _load_and_freeze_primary(self, ckpt_path, use_ema, vel_prefix):
        """Require the requested EMA instead of silently falling back to raw weights."""
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not use_ema or not checkpoint.get("ema_weights"):
            raise ValueError("The MRI primary checkpoint must contain ema_weights")
        step = checkpoint.get("global_step")
        if self.expected_primary_step is not None and step != self.expected_primary_step:
            raise ValueError(f"Expected primary step {self.expected_primary_step}, got {step}")
        source_gain = checkpoint.get("mri_model_config", {}).get("max_resample_gain")
        model_gain = getattr(self.model, "max_resample_gain", None)
        if source_gain != model_gain:
            raise ValueError(f"Primary checkpoint gain {source_gain} does not match model gain {model_gain}")
        self.model.load_state_dict(checkpoint["ema_weights"], strict=True)
        self.model.requires_grad_(False)
        self.model.eval()
        self._primary_frozen = True
        self.primary_checkpoint_info = {
            "path": str(Path(ckpt_path).resolve()), "global_step": step,
            "weights": "ema_weights", "max_resample_gain": source_gain,
        }

    def train(self, mode=True):
        super().train(mode)
        if self._primary_frozen:
            self.model.eval()
        return self

    def on_load_checkpoint(self, checkpoint):
        saved = checkpoint.get("mri_model_config", {})
        if self.oracle_metadata_identity is not None:
            if saved.get("noise_model") != MRI_ORACLE_COVARIANCE_VERSION:
                raise ValueError("Resume requires a checkpoint trained with the final oracle PSD metadata")
            if saved.get("oracle_metadata_identity") != self.oracle_metadata_identity:
                raise ValueError("Resume cache directory and frozen primary identity must match the checkpoint")
        super().on_load_checkpoint(checkpoint)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["mri_model_config"] = {
            "version": 6, "stage": 2,
            "max_resample_gain": getattr(self.model, "max_resample_gain", None),
            "aux_max_resample_gain": getattr(self.aux_net, "max_resample_gain", None),
            "primary_checkpoint": self.primary_checkpoint_info,
            "primary_frozen": True, "image_shape": list(self.image_shape),
            "primary_base_channels": getattr(self.model, "base_channels", None),
            "aux_base_channels": getattr(self.aux_net, "base_channels", None),
            "fixed_t": self.fixed_t, "sample_t_cutoff": self.sample_t_cutoff,
            "sample_time_rho": self.sample_time_rho,
            "sample_n_steps": self.sample_n_steps, "sample_method": self.sample_method,
            "sample_atol": self.sample_atol, "sample_rtol": self.sample_rtol,
            "output_formula": self.output_formula,
            "aux_delta_min": self.aux_delta_min, "aux_delta_max": self.aux_delta_max,
            "aux_delta_schedule": self.aux_delta_schedule,
            "kappa_min": self.kappa_min, "kappa_max": self.kappa_max,
            "kappa_schedule": self.kappa_schedule,
            "noise_model": MRI_ORACLE_COVARIANCE_VERSION,
            "joint_condition_noise": False,
            "condition": "fixed_normalized_complex_zero_filled",
        }
        checkpoint["mri_model_config"]["oracle_metadata_identity"] = self.oracle_metadata_identity

    def _require_condition(self, state):
        if self._condition is None:
            raise ValueError("MRI correction requires a zero-filled condition")
        if self._condition.shape != state.shape:
            raise ValueError("MRI condition and state must have identical shapes")
        return self._condition

    def _predict_velocity(self, y, t):
        condition = self._require_condition(y)
        out = self.model(torch.cat((y, condition), dim=1), t)
        velocity = out[self.primary_vel_key] if isinstance(out, dict) else out
        if velocity.shape != y.shape:
            raise ValueError("MRI primary must return two state-shaped velocity channels")
        return velocity

    def _evaluate_correction(self, y, t, stopgrad_anchor=True, v=None):
        condition = self._require_condition(y)
        if v is None:
            with torch.no_grad() if stopgrad_anchor else nullcontext():
                v = self._predict_velocity(y, t)
        tb = t.view(-1, 1, 1, 1)
        score = (tb * v - y) / (1.0 - tb).clamp(min=1e-3)
        if stopgrad_anchor:
            score = score.detach()
        out = self.aux_net(torch.cat((y, score, condition), dim=1), t)
        if isinstance(out, dict):
            modulation, residual = out[self.aux_mod_key], out[self.aux_res_key]
        else:
            modulation, residual = out.chunk(2, dim=1)
        if modulation.shape != y.shape or residual.shape != y.shape:
            raise ValueError("MRI auxiliary heads must each match the two-channel state")
        return modulation * score + residual

    def training_step(self, batch, batch_idx):
        z = batch["noisy"]
        if z.ndim != 4 or tuple(z.shape[1:]) != tuple(self.image_shape):
            raise ValueError(f"Expected MRI target shape [B, {self.image_shape}]")
        params = batch.get("corruption_params", {})
        if "sigma" not in params:
            raise ValueError("MRI stage two requires the estimated per-slice sigma")
        sigma = params["sigma"]
        if (not isinstance(sigma, torch.Tensor) or sigma.numel() != z.shape[0]
                or not torch.isfinite(sigma).all() or (sigma < 0).any()):
            raise ValueError("MRI sigma must contain one finite nonnegative value per slice")
        missing = {"raw_spectral_power", "scale"}.difference(params)
        if missing:
            raise ValueError(f"MRI oracle covariance training is missing {sorted(missing)}")
        previous = self._condition
        self._condition = batch["condition"]
        try:
            self._require_condition(z)
            return super().training_step(batch, batch_idx)
        finally:
            self._condition = previous

    def _check_condition(self, condition):
        if (condition.ndim != 4 or tuple(condition.shape[1:]) != tuple(self.image_shape)
                or not condition.is_floating_point()):
            raise ValueError(f"Expected floating MRI condition [B, {self.image_shape}]")
        parameter = next(self.model.parameters())
        return condition.to(device=parameter.device, dtype=parameter.dtype)

    @contextmanager
    def _conditioned_eval(self, condition):
        previous, was_training = self._condition, self.training
        self._condition = condition
        self.eval()
        try:
            yield
        finally:
            self._condition = previous
            self.train(was_training)

    @torch.no_grad()
    def integrate_bridge(self, condition, *, n_steps=None, solver=None, atol=None, rtol=None,
                         seed=None, generator=None):
        """Integrate the frozen primary's bridge from the prior to ``sample_t_cutoff``.

        Uses only the primary, which is frozen in stage two, so for a given seed the returned
        state is the same for every stage-two checkpoint and for current or EMA auxiliary weights.
        ``euler``/``heun`` use the repository's stage-two grid (``n_steps - 1`` dense updates);
        adaptive ``dopri5`` (torchdiffeq) ignores ``n_steps``, and ``atol``/``rtol`` default to
        the model's ``sample_atol``/``sample_rtol``.
        """
        condition = self._check_condition(condition)
        n_steps = self.sample_n_steps if n_steps is None else n_steps
        solver = self.sample_method if solver is None else solver
        if not isinstance(n_steps, int) or n_steps < 2:
            raise ValueError("MRI stage-two sampling requires n_steps >= 2")
        if solver not in ("euler", "heun", "dopri5"):
            raise ValueError("MRI stage-two sampling supports euler, heun or dopri5")
        atol = self.sample_atol if atol is None else atol
        rtol = self.sample_rtol if rtol is None else rtol
        if seed is not None and generator is not None:
            raise ValueError("Pass seed or generator, not both")
        if seed is not None:
            generator = torch.Generator(device=condition.device).manual_seed(seed)
        y = torch.randn(condition.shape, device=condition.device,
                        dtype=condition.dtype, generator=generator)
        times = _build_timesteps(n_steps, self.sample_time_rho,
                                 self.sample_t_cutoff, condition.device)[:-1]
        with self._conditioned_eval(condition):
            if solver == "dopri5":
                import torchdiffeq

                def vector_field(t_scalar, state):
                    return self._predict_velocity(state, t_scalar.reshape(1).expand(state.shape[0]))

                span = torch.stack((times[0], times[-1])).to(condition.dtype)
                return torchdiffeq.odeint(vector_field, y, span, method="dopri5",
                                          atol=atol, rtol=rtol)[-1]
            for i in range(len(times) - 1):
                t = times[i].expand(y.shape[0])
                dt = times[i + 1] - times[i]
                velocity = self._predict_velocity(y, t)
                if solver == "heun":
                    next_velocity = self._predict_velocity(
                        y + dt * velocity, times[i + 1].expand(y.shape[0]))
                    velocity = (velocity + next_velocity) / 2
                y = y + dt * velocity
            return y

    @torch.no_grad()
    def endpoint_components(self, condition, state, *, velocity=None, use_ema=True):
        """Endpoint readout at ``sample_t_cutoff`` from a bridge ``state`` at that time.

        The uncorrected endpoint proposal is ``y + (1-t)*v`` and the approximate clean endpoint
        adds ``t*g``. ``velocity`` (the primary's output at the state) may be passed when it is
        already known; it does not depend on the auxiliary weights.
        """
        condition = self._check_condition(condition)
        state = state.to(device=condition.device, dtype=condition.dtype)
        t = torch.full((state.shape[0],), float(self.sample_t_cutoff),
                       device=state.device, dtype=state.dtype)
        with self._conditioned_eval(condition), (self._use_ema_weights() if use_ema else nullcontext()):
            if velocity is None:
                velocity = self._predict_velocity(state, t)
            velocity = velocity.to(device=state.device, dtype=state.dtype)
            correction = self._evaluate_correction(state, t, stopgrad_anchor=False, v=velocity)
            tb = t.view(-1, 1, 1, 1)
            noisy_endpoint = state + (1.0 - tb) * velocity
            return {"noisy_endpoint": noisy_endpoint,
                    "clean_endpoint": noisy_endpoint + tb * correction}

    @torch.no_grad()
    def generate_components(self, condition, *, n_steps=None, solver=None, atol=None, rtol=None,
                            seed=None, generator=None, use_ema=True):
        """Return corrected and uncorrected endpoints from the same bridge.

        ``integrate_bridge`` to ``sample_t_cutoff``, then ``endpoint_components``. Neither output
        is the intermediate noisy bridge state at time t.
        """
        state = self.integrate_bridge(condition, n_steps=n_steps, solver=solver, atol=atol,
                                      rtol=rtol, seed=seed, generator=generator)
        return self.endpoint_components(condition, state, use_ema=use_ema)

    def generate(self, condition, *, return_components=False, **kwargs):
        components = self.generate_components(condition, **kwargs)
        return components if return_components else components["clean_endpoint"]
