"""pi0.5 analogue of utils/source_model.py: build a prefix cache once per observation batch, then
sample forward (t:1->0, like `Pi0.sample_actions`) and reverse-integrate (t:0->1, for FRS's
action_cache) through the same flow-matching velocity field.

Kept separate from the repository's SmolVLA source-model adapter so this deployment runtime
does not import the SmolVLA model stack. It only shares the base-model-agnostic reverse ODE
solvers in `utils/integration.py`.

The caching/jit pattern follows `lerobot.policies.pi05_jax.nnx_utils.module_jit`'s documented
technique: split state outside jit, merge inside.
"""

from __future__ import annotations

from typing import Any, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from utils.reversal import REVERSE_STEPS, require_reverse_steps
from lerobot.policies.pi05_jax import Observation, Pi0, frs as _frs
from lerobot.policies.pi05_jax.frs import Pi0PrefixCache
from .integration import (
    euler_integrate_velocity,
    fireflow_integrate_velocity,
    slerpflow_integrate_velocity,
)

ReverseSolver = Literal["euler", "fireflow", "slerpflow"]

# Keyed by `_cache_key`; values are jitted functions taking `state` as their first argument.
# Deliberately hold no reference to any `Pi0` (nor to its weights) -- see `_cache_key`.
_PREFIX_CACHE: dict[tuple, Any] = {}
_SAMPLE_CACHE: dict[tuple, Any] = {}
_SAMPLE_FROM_RNG_CACHE: dict[tuple, Any] = {}
_REVERSE_CACHE: dict[tuple, Any] = {}
_REVERSE_SOLVERS = {
    "euler": euler_integrate_velocity,
    "fireflow": fireflow_integrate_velocity,
    "slerpflow": slerpflow_integrate_velocity,
}


def _cache_key(model: Pi0, *extra: Any) -> tuple:
    """Cache key for the jitted wrappers below.

    `id(model)` alone would NOT be safe across multiple sequentially created `Pi0` instances:
    CPython can hand a new model a freed object's address, making `id()` collide across distinct
    models.

    Two things together make collisions harmless here:
      * the architecture fields below, so two *differently shaped* models can't share an entry;
      * `state` staying a runtime argument (never closed over), so the weights always come from
        the caller. A collision between identically shaped models then just reuses an
        interchangeable `graphdef` plus an already-compiled trace.

    Cache values must therefore never capture `model` or its weights -- that would both resurrect
    the staleness hazard and pin every dataset's model in (GPU) memory for the whole run.
    """
    return (
        id(model),
        model.action_dim,
        model.action_horizon,
        model.max_token_len,
        model.pi05,
        tuple(model.image_keys),
        *extra,
    )


def _jitted_prefix(model: Pi0):
    cache_key = _cache_key(model)
    jitted = _PREFIX_CACHE.get(cache_key)
    if jitted is None:
        graphdef, _ = nnx.split(model)

        @jax.jit
        def jitted(state: nnx.State, observation: Observation) -> Pi0PrefixCache:
            return _frs.build_prefix_cache(nnx.merge(graphdef, state), observation)

        _PREFIX_CACHE[cache_key] = jitted
    return jitted


def _jitted_sample(model: Pi0, *, num_steps: int):
    cache_key = _cache_key(model, num_steps)
    jitted = _SAMPLE_CACHE.get(cache_key)
    if jitted is None:
        graphdef, _ = nnx.split(model)

        @jax.jit
        def jitted(state: nnx.State, cache: Pi0PrefixCache, noise: jax.Array) -> jax.Array:
            merged = nnx.merge(graphdef, state)
            dt = -1.0 / num_steps
            batch = noise.shape[0]

            def body(step: jax.Array, x_t: jax.Array) -> jax.Array:
                t = jnp.full((batch,), 1.0 + step.astype(jnp.float32) * dt, dtype=jnp.float32)
                return x_t + dt * _frs.denoise_step(merged, cache, x_t, t)

            return jax.lax.fori_loop(0, num_steps, body, noise)

        _SAMPLE_CACHE[cache_key] = jitted
    return jitted


def _jitted_sample_from_rng(model: Pi0, *, num_steps: int):
    """保留 Pi0.sample_actions 的噪声生成和时间累加，避免按步号重算 t 造成舍入差异。"""
    cache_key = _cache_key(model, num_steps)
    jitted = _SAMPLE_FROM_RNG_CACHE.get(cache_key)
    if jitted is None:
        graphdef, _ = nnx.split(model)
        action_shape = (model.action_horizon, model.action_dim)

        @jax.jit
        def jitted(state: nnx.State, cache: Pi0PrefixCache, rng: jax.Array) -> jax.Array:
            merged = nnx.merge(graphdef, state)
            batch_size = cache.observation.state.shape[0]
            noise = jax.random.normal(rng, (batch_size, *action_shape))
            dt = -1.0 / num_steps

            def step(carry):
                x_t, time = carry
                velocity = _frs.denoise_step(merged, cache, x_t, jnp.broadcast_to(time, batch_size))
                return x_t + dt * velocity, time + dt

            return jax.lax.while_loop(lambda carry: carry[1] >= -dt / 2, step, (noise, 1.0))[0]

        _SAMPLE_FROM_RNG_CACHE[cache_key] = jitted
    return jitted


def validate_reverse_config(num_steps: int, solver: ReverseSolver) -> None:
    """在消耗采样随机数之前拒绝非法反演配置。"""
    require_reverse_steps(num_steps)
    if solver not in _REVERSE_SOLVERS:
        raise ValueError(f"solver must be one of {tuple(_REVERSE_SOLVERS)}, got {solver!r}.")


def _jitted_reverse(model: Pi0, *, num_steps: int, solver: ReverseSolver):
    validate_reverse_config(num_steps, solver)
    cache_key = _cache_key(model, num_steps, solver)
    jitted = _REVERSE_CACHE.get(cache_key)
    if jitted is None:
        integrate = _REVERSE_SOLVERS[solver]
        graphdef, _ = nnx.split(model)

        @jax.jit
        def jitted(state: nnx.State, cache: Pi0PrefixCache, actions: jax.Array) -> jax.Array:
            merged = nnx.merge(graphdef, state)

            def velocity_fn(x: jax.Array, t: jax.Array) -> jax.Array:
                return _frs.denoise_step(merged, cache, x, t)

            return integrate(velocity_fn, jnp.asarray(actions, dtype=jnp.float32), num_steps=num_steps)

        _REVERSE_CACHE[cache_key] = jitted
    return jitted


def build_prefix_cache(model: Pi0, observation: Observation) -> Pi0PrefixCache:
    """JIT-compiled `frs.build_prefix_cache` (one image/language encode per observation batch)."""
    _, state = nnx.split(model)
    return _jitted_prefix(model)(state, observation)


def sample_actions_with_prefix(
    model: Pi0,
    observation: Observation,
    rng: jax.Array,
    *,
    num_steps: int,
) -> tuple[jax.Array, nnx.State, Pi0PrefixCache]:
    """Sample with the online Pi0 RNG semantics and retain the prefix for reversal."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    _, state = nnx.split(model)
    cache = _jitted_prefix(model)(state, observation)
    actions = _jitted_sample_from_rng(model, num_steps=num_steps)(state, cache, rng)
    return actions, state, cache


def reverse_actions_with_prefix(
    model: Pi0,
    actions: jax.Array,
    state: nnx.State,
    cache: Pi0PrefixCache,
    *,
    num_steps: int,
    solver: ReverseSolver,
) -> jax.Array:
    """Reverse model-space actions using the prefix built for their sampling."""
    return _jitted_reverse(model, num_steps=num_steps, solver=solver)(
        state, cache, jnp.asarray(actions, dtype=jnp.float32)
    )


def sample_and_reverse(
    model: Pi0,
    observation: Observation,
    noise: jax.Array,
    *,
    sample_steps: int,
    reverse_steps: int = REVERSE_STEPS,
    solver: ReverseSolver = "fireflow",
) -> tuple[jax.Array, jax.Array]:
    """One shared prefix encode, then sample t:1->0 and reverse t:0->1. Mirrors
    utils/source_model.py:sample_and_reverse for SmolVLA."""
    reverse = _jitted_reverse(model, num_steps=reverse_steps, solver=solver)
    if sample_steps <= 0:
        raise ValueError("sample_steps must be positive.")

    # Split once and reuse for all three calls -- `nnx.split` walks the whole module graph, so
    # doing it per call would repeat that work three times per batch for no benefit.
    _, state = nnx.split(model)
    cache = _jitted_prefix(model)(state, observation)
    predicted = _jitted_sample(model, num_steps=sample_steps)(state, cache, noise)
    x_base = reverse(state, cache, predicted)
    return predicted, x_base


def reverse_integrate_actions(
    model: Pi0,
    observation: Observation,
    actions: jax.Array,
    *,
    num_steps: int = REVERSE_STEPS,
    solver: ReverseSolver = "euler",
) -> jax.Array:
    """Integrate model-space actions from data time t=0 to base noise time t=1."""
    reverse = _jitted_reverse(model, num_steps=num_steps, solver=solver)
    _, state = nnx.split(model)
    cache = _jitted_prefix(model)(state, observation)
    return reverse(state, cache, jnp.asarray(actions, dtype=jnp.float32))
