"""FRS-only CNF likelihood under an explicit standard-normal base assumption.

This is not the likelihood of the deployed VLA -> reverse -> FRS pipeline.
FRS uses t=0 for its base and t=1 for actions, opposite to SmolVLA/DECO.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import nnx, struct

from train_smolvla_frs.utils.integration import (
    euler_integrate_velocity,
    fireflow_integrate_velocity,
)

VelocityFn = Callable[[jax.Array, jax.Array], jax.Array]
MODALITIES = ("vision", "tactile", "language_prompt", "state")


@struct.dataclass
class LikelihoodResult:
    x_base: jax.Array
    # Signed integral of div(v_FRS) from t=1 to t=0; logp = log_p_base + this.
    divergence_integral: jax.Array
    log_p_base: jax.Array
    log_likelihood: jax.Array
    roundtrip_mse: jax.Array | None = None


def standard_normal_log_prob(x: jax.Array) -> jax.Array:
    event_size = x.shape[1] * x.shape[2]
    return -0.5 * (jnp.sum(jnp.square(x), axis=(1, 2)) + event_size * jnp.log(2.0 * jnp.pi))


def velocity_and_trace(
    velocity_fn: VelocityFn,
    x: jax.Array,
    t: jax.Array,
    step_key: jax.Array,
    sample_ids: jax.Array,
    *,
    num_samples: int,
) -> tuple[jax.Array, jax.Array]:
    """Rademacher JVP trace; probes depend on sample ID, not batch position.

    Full/ablated conditions must pass the same seed, sample IDs and step grid.
    The velocity function must not mix samples across the batch dimension.
    """
    if num_samples <= 0:
        raise ValueError("hutchinson_samples must be positive")
    sample_keys = jax.vmap(lambda index: jax.random.fold_in(step_key, index))(sample_ids)

    def body(carry, probe_index):
        trace, _ = carry
        probes = jax.vmap(
            lambda key: jax.random.rademacher(
                jax.random.fold_in(key, probe_index), x.shape[1:], dtype=jnp.float32
            )
        )(sample_keys)
        velocity, tangent = jax.jvp(lambda value: velocity_fn(value, t), (x,), (probes,))
        return (trace + jnp.sum(probes * tangent, axis=(1, 2)), velocity), None

    (trace, velocity), _ = jax.lax.scan(
        body,
        (jnp.zeros(x.shape[0], dtype=jnp.float32), jnp.zeros_like(x)),
        jnp.arange(num_samples),
    )
    return velocity, trace / num_samples


def integrate_gt_to_base(
    velocity_fn: VelocityFn,
    gt_actions: jax.Array,
    *,
    num_steps: int,
    hutchinson_samples: int = 4,
    hutchinson_seed: int = 0,
    sample_ids: jax.Array | None = None,
    ode_solver: str = "fireflow",
    check_roundtrip: bool = True,
) -> LikelihoodResult:
    """Invert FRS from GT at t=1 to t=0 and integrate the signed divergence.

    dx = v * dt and dr = div(v) * dt with NEGATIVE dt. There is no additional
    velocity or divergence sign flip. This approximates the continuous ODE's
    density, not the exact determinant of the finite-step numerical solver.
    """
    if num_steps <= 0 or hutchinson_samples <= 0:
        raise ValueError("num_steps and hutchinson_samples must be positive")
    if ode_solver not in ("euler", "fireflow"):
        raise ValueError("ode_solver must be euler or fireflow")
    x = jnp.asarray(gt_actions, dtype=jnp.float32)
    if x.ndim != 3 or min(x.shape) <= 0:
        raise ValueError("expected non-empty GT actions [B,H,D]")
    if sample_ids is None:
        sample_ids = jnp.arange(x.shape[0], dtype=jnp.uint32)
    sample_ids = jnp.asarray(sample_ids, dtype=jnp.uint32)
    if sample_ids.shape != (x.shape[0],):
        raise ValueError("expected sample_ids [B]")

    dt = jnp.asarray(-1.0 / num_steps, dtype=jnp.float32)
    key = jax.random.PRNGKey(hutchinson_seed)

    def traced(value, time, step):
        return velocity_and_trace(
            velocity_fn,
            value,
            time,
            jax.random.fold_in(key, step),
            sample_ids,
            num_samples=hutchinson_samples,
        )

    def euler_body(carry, step):
        value, integral = carry
        time = jnp.full((x.shape[0],), 1.0 + step * dt)
        velocity, divergence = traced(value, time, step)
        return (value + dt * velocity, integral + dt * divergence), None

    integral = jnp.zeros(x.shape[0], dtype=jnp.float32)
    if ode_solver == "euler":
        (base, integral), _ = jax.lax.scan(euler_body, (x, integral), jnp.arange(num_steps))
    else:
        initial_velocity = velocity_fn(x, jnp.ones(x.shape[0], dtype=jnp.float32))

        def fireflow_body(carry, step):
            value, integral, previous_velocity = carry
            mid_time = jnp.full((x.shape[0],), 1.0 + (step + 0.5) * dt)
            mid_value = value + 0.5 * dt * previous_velocity
            velocity, divergence = traced(mid_value, mid_time, step)
            return (value + dt * velocity, integral + dt * divergence, velocity), None

        (base, integral, _), _ = jax.lax.scan(
            fireflow_body, (x, integral, initial_velocity), jnp.arange(num_steps)
        )
    log_base = standard_normal_log_prob(base)
    roundtrip_mse = None
    if check_roundtrip:
        integrate = fireflow_integrate_velocity if ode_solver == "fireflow" else euler_integrate_velocity
        reconstructed = integrate(velocity_fn, base, num_steps=num_steps)
        roundtrip_mse = jnp.mean(jnp.square(reconstructed - x), axis=(1, 2))
    return LikelihoodResult(base, integral, log_base, log_base + integral, roundtrip_mse)


def resolve_modalities(config, requested: Sequence[str], *, strict: bool = False):
    """Never report absent visual/language paths as measured zero contributions."""
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("modalities must be non-empty and unique")
    supported, skipped = [], {}
    for modality in requested:
        if modality not in MODALITIES:
            raise ValueError(f"unknown modality: {modality}")
        if modality in ("vision", "language_prompt"):
            reason = "No direct FRS conditioning path; pipeline conditional base density is not modeled."
        elif modality == "state" and not config.state_conditioning:
            reason = "Checkpoint has no state-conditioning token."
        elif modality == "tactile" and getattr(config, "zero_tactile_tokens", False):
            reason = "Checkpoint already zeros tactile conditioning tokens."
        else:
            supported.append(modality)
            continue
        skipped[modality] = reason
    if strict and skipped:
        raise ValueError(f"Unavailable FRS modalities: {skipped}")
    if not supported:
        raise ValueError(f"No directly conditioned modalities to evaluate: {skipped}")
    return tuple(supported), skipped


def ablate_condition(condition: jax.Array, modality: str, *, state_conditioning: bool) -> jax.Array:
    """Zero post-encoder tokens, keeping token count and other conditions fixed.

    This is a fixed null-token intervention, not marginalization over inputs.
    State comes first, followed by tactile tokens (model.encode_condition).
    """
    if condition.ndim != 3:
        raise ValueError("expected condition tokens [B,N,D]")
    if modality == "tactile":
        return condition.at[:, int(state_conditioning) :, :].set(0.0)
    if modality == "state" and state_conditioning:
        return condition.at[:, :1, :].set(0.0)
    raise ValueError(f"No ablation path for {modality}")


class FRSLikelihoodEvaluator:
    """Frozen NNX model, cached condition encoding and paired likelihood scans."""

    def __init__(
        self,
        model,
        *,
        num_steps=80,
        hutchinson_samples=4,
        hutchinson_seed=0,
        ode_solver="fireflow",
        check_roundtrip=True,
    ):
        if (
            not getattr(model.config, "use_flow_matching", True)
            or getattr(model.config, "output_mode", "flow") != "flow"
        ):
            raise ValueError("FRS likelihood requires use_flow_matching=true")
        if num_steps <= 0 or hutchinson_samples <= 0:
            raise ValueError("num_steps and hutchinson_samples must be positive")
        if ode_solver not in ("euler", "fireflow"):
            raise ValueError("ode_solver must be euler or fireflow")
        self.config = model.config
        graphdef, self.model_state = nnx.split(model)

        @jax.jit
        def encode(model_state, tactile, state):
            functional_model = nnx.merge(graphdef, model_state)
            # Preserve uint8 inputs: the checkpoint's image encoder divides by 255.
            return functional_model.encode_condition(tactile, state)

        @jax.jit
        def integrate(model_state, condition, gt, sample_ids):
            functional_model = nnx.merge(graphdef, model_state)
            return integrate_gt_to_base(
                lambda x, t: functional_model.velocity_from_condition(x, t, condition),
                gt,
                num_steps=num_steps,
                hutchinson_samples=hutchinson_samples,
                hutchinson_seed=hutchinson_seed,
                sample_ids=sample_ids,
                ode_solver=ode_solver,
                check_roundtrip=check_roundtrip,
            )

        self._encode = encode
        self._integrate = integrate

    def evaluate(self, gt, tactile, state, *, sample_ids, modalities=("tactile", "state")):
        modalities, _ = resolve_modalities(self.config, modalities, strict=True)
        if gt.shape[1:] != (self.config.action_horizon, self.config.action_dim):
            raise ValueError("GT action shape does not match FRS checkpoint")
        if gt.shape[0] != tactile.shape[0] or (state is not None and gt.shape[0] != state.shape[0]):
            raise ValueError("GT, tactile and state batch sizes must match")
        if getattr(self.config, "tactile_encoder_trainable", False) and tactile.ndim != 6:
            raise ValueError(
                "Trainable-encoder checkpoint requires raw tactile images for faithful evaluation"
            )
        condition = self._encode(self.model_state, tactile, state)
        full = self._integrate(self.model_state, condition, gt, sample_ids)
        ablated = {
            modality: self._integrate(
                self.model_state,
                ablate_condition(condition, modality, state_conditioning=self.config.state_conditioning),
                gt,
                sample_ids,
            )
            for modality in modalities
        }
        return full, ablated
