"""Continuous-normalizing-flow likelihood evaluation for PyTorch DECO."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

DECO_MODALITIES = ("vision", "tactile", "language_prompt", "state")
ODE_SOLVER_EULER = "euler"
ODE_SOLVER_FIREFLOW = "fireflow"
ODE_SOLVERS = (ODE_SOLVER_EULER, ODE_SOLVER_FIREFLOW)


@dataclasses.dataclass(frozen=True)
class DECOConditionContext:
    """DECO condition tensors that are constant along an action ODE."""

    image_features: Tensor
    image_rotary_emb: tuple[Tensor, Tensor]
    state_embedding: Tensor | None
    tactile_tokens: Tensor | None
    task_embedding: Tensor | None

    @property
    def batch_size(self) -> int:
        return int(self.image_features.shape[0])


@dataclasses.dataclass(frozen=True)
class LikelihoodIntegrationResult:
    """Result of transporting normalized GT actions to the Gaussian base."""

    x_base: Tensor
    divergence_integral: Tensor
    log_p_base: Tensor
    log_likelihood: Tensor


VelocityFn = Callable[[Tensor, Tensor], Tensor]


def supported_modalities(model: nn.Module) -> tuple[str, ...]:
    """Return only modalities that have an active conditioning path."""

    supported = ["vision"]
    if bool(getattr(model, "use_tactile", False)):
        supported.append("tactile")
    if bool(getattr(model, "use_task_condition", False)):
        supported.append("language_prompt")
    if bool(getattr(model, "obs_state", False)):
        supported.append("state")
    return tuple(supported)


def _detach_rotary(value: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError("DECO image rotary embedding must be a pair of tensors")
    return value[0].detach(), value[1].detach()


def build_condition_context(
    model: nn.Module,
    images: Tensor,
    observation: Tensor,
    *,
    tactile_images: Tensor | None = None,
    task_index: Tensor | None = None,
) -> DECOConditionContext:
    """Encode DECO conditions once for reuse at every likelihood ODE step."""

    if images.ndim != 5 or images.shape[0] != observation.shape[0]:
        raise ValueError(
            "images must be [B,N,3,H,W] and share observation batch size, "
            f"got images={tuple(images.shape)}, observation={tuple(observation.shape)}"
        )
    num_cameras = int(getattr(model, "num_cameras", images.shape[1]))
    if images.shape[1] != num_cameras:
        raise ValueError(
            f"DECO expects {num_cameras} visual cameras, got {images.shape[1]}"
        )

    camera_images = tuple(images[:, index] for index in range(num_cameras))
    with torch.no_grad():
        image_features, image_rotary_emb = model.img_encoding(*camera_images)
        state_embedding = None
        if bool(getattr(model, "obs_state", False)):
            state_embedding = model.obs_encoder(observation)

        tactile_tokens = None
        if bool(getattr(model, "use_tactile", False)):
            if not bool(getattr(model, "tactile_image_mode", False)):
                raise ValueError(
                    "DECO modality evaluation currently supports Stage2 tactile-image "
                    "conditioning, not legacy vector tactile inputs"
                )
            if tactile_images is None:
                raise ValueError("this DECO checkpoint requires tactile_images")
            tactile_tokens = model.encode_tactile_images(tactile_images)

        task_embedding = None
        if bool(getattr(model, "use_task_condition", False)):
            if task_index is None:
                raise ValueError("this task-conditioned DECO checkpoint requires task_index")
            task_embedding = model.task_encoder(task_index)

    return DECOConditionContext(
        image_features=image_features.detach(),
        image_rotary_emb=_detach_rotary(image_rotary_emb),
        state_embedding=None if state_embedding is None else state_embedding.detach(),
        tactile_tokens=None if tactile_tokens is None else tactile_tokens.detach(),
        task_embedding=None if task_embedding is None else task_embedding.detach(),
    )


def ablate_condition_context(
    context: DECOConditionContext,
    modality: str,
) -> DECOConditionContext:
    """Remove one encoded DECO condition without changing tensor geometry."""

    if modality == "vision":
        return dataclasses.replace(
            context,
            image_features=torch.zeros_like(context.image_features),
        )
    if modality == "tactile":
        if context.tactile_tokens is None:
            raise ValueError("tactile is unavailable in this DECO checkpoint")
        # ``None`` skips the tactile cross-attention term while retaining the
        # Stage2 PI adapters, matching a zero tactile-gate intervention.
        return dataclasses.replace(context, tactile_tokens=None)
    if modality == "language_prompt":
        if context.task_embedding is None:
            raise ValueError(
                "language_prompt is unavailable: DECO has no text encoder and this "
                "checkpoint does not enable task conditioning"
            )
        return dataclasses.replace(
            context,
            task_embedding=torch.zeros_like(context.task_embedding),
        )
    if modality == "state":
        if context.state_embedding is None:
            raise ValueError("state is unavailable in this DECO checkpoint")
        return dataclasses.replace(
            context,
            state_embedding=torch.zeros_like(context.state_embedding),
        )
    raise ValueError(
        f"unsupported modality {modality!r}; expected one of {DECO_MODALITIES}"
    )


def predict_velocity_with_context(
    model: nn.Module,
    context: DECOConditionContext,
    x: Tensor,
    t: Tensor,
) -> Tensor:
    """Evaluate DECO's trained velocity field at a specified action and time."""

    if x.ndim != 3:
        raise ValueError(f"DECO action state must be [B,H,A], got {tuple(x.shape)}")
    if x.shape[0] != context.batch_size:
        raise ValueError(
            f"action/context batch mismatch: {x.shape[0]} != {context.batch_size}"
        )
    if t.ndim == 0:
        t = t.expand(x.shape[0])
    if t.shape != (x.shape[0],):
        raise ValueError(f"DECO flow time must be [B], got {tuple(t.shape)}")

    time_condition = model.time_embedd(t)
    if context.state_embedding is not None:
        time_condition = time_condition + context.state_embedding
    if context.task_embedding is not None:
        time_condition = time_condition + context.task_embedding
    _, velocity = model.atten_forward(
        context.image_features,
        x,
        image_rotary_emb=context.image_rotary_emb,
        t=time_condition,
        tactile=context.tactile_tokens,
    )
    return velocity


def _step_generator(device: torch.device, seed: int, step_index: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) + 1_000_003 * int(step_index))
    return generator


def velocity_and_hutchinson_trace(
    velocity_fn: VelocityFn,
    x: Tensor,
    t: Tensor,
    *,
    step_index: int,
    hutchinson_samples: int,
    hutchinson_seed: int,
) -> tuple[Tensor, Tensor]:
    """Estimate ``div v`` with paired Rademacher VJP probes."""

    if hutchinson_samples <= 0:
        raise ValueError(f"hutchinson_samples must be positive, got {hutchinson_samples}")
    generator = _step_generator(x.device, hutchinson_seed, step_index)
    with torch.enable_grad():
        x_arg = x.detach().requires_grad_(True)
        velocity = velocity_fn(x_arg, t)
        if velocity.shape != x_arg.shape:
            raise ValueError(
                f"DECO velocity shape mismatch: {tuple(velocity.shape)} != {tuple(x_arg.shape)}"
            )
        trace = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for sample_index in range(hutchinson_samples):
            probe = torch.randint(
                0,
                2,
                x.shape,
                generator=generator,
                device=x.device,
                dtype=torch.int64,
            ).to(dtype=x.dtype)
            probe = probe * 2.0 - 1.0
            vector_jacobian = torch.autograd.grad(
                velocity,
                x_arg,
                grad_outputs=probe,
                retain_graph=sample_index + 1 < hutchinson_samples,
                create_graph=False,
            )[0]
            trace = trace + (vector_jacobian * probe).flatten(start_dim=1).sum(dim=1)
    return velocity.detach(), trace.detach() / float(hutchinson_samples)


def _euler_integrate(
    velocity_fn: VelocityFn,
    x: Tensor,
    *,
    num_steps: int,
    hutchinson_samples: int,
    hutchinson_seed: int,
) -> tuple[Tensor, Tensor]:
    dt = 1.0 / num_steps
    divergence_integral = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    for step in range(num_steps):
        t = torch.full((x.shape[0],), step * dt, device=x.device, dtype=x.dtype)
        velocity, divergence = velocity_and_hutchinson_trace(
            velocity_fn,
            x,
            t,
            step_index=step,
            hutchinson_samples=hutchinson_samples,
            hutchinson_seed=hutchinson_seed,
        )
        x = x + dt * velocity
        divergence_integral = divergence_integral + dt * divergence
    return x, divergence_integral


def _fireflow_integrate(
    velocity_fn: VelocityFn,
    x: Tensor,
    *,
    num_steps: int,
    hutchinson_samples: int,
    hutchinson_seed: int,
) -> tuple[Tensor, Tensor]:
    """FireFlow modified midpoint with divergence at its field evaluations."""

    dt = 1.0 / num_steps
    t0 = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    with torch.no_grad():
        initial_velocity = velocity_fn(x, t0)
    midpoint = x + 0.5 * dt * initial_velocity
    midpoint_time = torch.full(
        (x.shape[0],), 0.5 * dt, device=x.device, dtype=x.dtype
    )
    previous_mid_velocity, divergence = velocity_and_hutchinson_trace(
        velocity_fn,
        midpoint,
        midpoint_time,
        step_index=0,
        hutchinson_samples=hutchinson_samples,
        hutchinson_seed=hutchinson_seed,
    )
    x = x + dt * previous_mid_velocity
    divergence_integral = dt * divergence

    for step in range(1, num_steps):
        midpoint = x + 0.5 * dt * previous_mid_velocity
        midpoint_time = torch.full(
            (x.shape[0],),
            (step + 0.5) * dt,
            device=x.device,
            dtype=x.dtype,
        )
        previous_mid_velocity, divergence = velocity_and_hutchinson_trace(
            velocity_fn,
            midpoint,
            midpoint_time,
            step_index=step,
            hutchinson_samples=hutchinson_samples,
            hutchinson_seed=hutchinson_seed,
        )
        x = x + dt * previous_mid_velocity
        divergence_integral = divergence_integral + dt * divergence
    return x, divergence_integral


def standard_normal_log_prob(x: Tensor) -> Tensor:
    event_size = math.prod(x.shape[1:])
    return -0.5 * (
        x.square().flatten(start_dim=1).sum(dim=1)
        + event_size * math.log(2.0 * math.pi)
    )


def integrate_to_base_log_likelihood(
    model: nn.Module,
    context: DECOConditionContext,
    reference_actions: Tensor,
    *,
    num_steps: int,
    hutchinson_samples: int = 1,
    hutchinson_seed: int = 0,
    ode_solver: str = ODE_SOLVER_FIREFLOW,
) -> LikelihoodIntegrationResult:
    """Compute normalized-action logp under a conditioned DECO flow."""

    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if ode_solver not in ODE_SOLVERS:
        raise ValueError(f"ode_solver must be one of {ODE_SOLVERS}, got {ode_solver!r}")
    actions = reference_actions.detach().to(
        device=context.image_features.device,
        dtype=context.image_features.dtype,
    )
    if actions.ndim != 3:
        raise ValueError(f"reference_actions must be [B,H,A], got {tuple(actions.shape)}")

    def velocity_fn(x: Tensor, t: Tensor) -> Tensor:
        return predict_velocity_with_context(model, context, x, t)

    integrator = _fireflow_integrate if ode_solver == ODE_SOLVER_FIREFLOW else _euler_integrate
    x_base, divergence_integral = integrator(
        velocity_fn,
        actions,
        num_steps=num_steps,
        hutchinson_samples=hutchinson_samples,
        hutchinson_seed=hutchinson_seed,
    )
    log_p_base = standard_normal_log_prob(x_base)
    return LikelihoodIntegrationResult(
        x_base=x_base,
        divergence_integral=divergence_integral,
        log_p_base=log_p_base,
        log_likelihood=log_p_base + divergence_integral,
    )


def compute_modality_contributions(
    model: nn.Module,
    context: DECOConditionContext,
    reference_actions: Tensor,
    *,
    modalities: Sequence[str],
    num_steps: int,
    hutchinson_samples: int = 1,
    hutchinson_seed: int = 0,
    ode_solver: str = ODE_SOLVER_FIREFLOW,
) -> tuple[
    LikelihoodIntegrationResult,
    dict[str, LikelihoodIntegrationResult],
    dict[str, Tensor],
]:
    """Compute paired full-minus-ablated logp for every requested modality."""

    if not modalities:
        raise ValueError("at least one modality is required")
    full = integrate_to_base_log_likelihood(
        model,
        context,
        reference_actions,
        num_steps=num_steps,
        hutchinson_samples=hutchinson_samples,
        hutchinson_seed=hutchinson_seed,
        ode_solver=ode_solver,
    )
    ablated_results = {}
    contributions = {}
    for modality in modalities:
        ablated_results[modality] = integrate_to_base_log_likelihood(
            model,
            ablate_condition_context(context, modality),
            reference_actions,
            num_steps=num_steps,
            hutchinson_samples=hutchinson_samples,
            hutchinson_seed=hutchinson_seed,
            ode_solver=ode_solver,
        )
        contributions[modality] = (
            full.log_likelihood - ablated_results[modality].log_likelihood
        )
    return full, ablated_results, contributions
