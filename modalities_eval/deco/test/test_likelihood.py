from __future__ import annotations

import pytest
import torch
from torch import nn

from modalities_eval.deco.likelihood import (
    DECO_MODALITIES,
    DECOConditionContext,
    ablate_condition_context,
    build_condition_context,
    compute_modality_contributions,
    integrate_to_base_log_likelihood,
    predict_velocity_with_context,
    supported_modalities,
    velocity_and_hutchinson_trace,
)


class ToyDECO(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_cameras = 2
        self.use_tactile = True
        self.tactile_image_mode = True
        self.use_task_condition = True
        self.obs_state = True
        self.alpha = 0.125
        self.obs_encoder = nn.Linear(2, 4, bias=False)
        self.task_encoder = nn.Embedding(3, 4)
        with torch.no_grad():
            self.obs_encoder.weight.fill_(0.25)
            self.task_encoder.weight.copy_(
                torch.tensor(
                    [
                        [0.1, 0.1, 0.1, 0.1],
                        [0.2, 0.2, 0.2, 0.2],
                        [0.3, 0.3, 0.3, 0.3],
                    ]
                )
            )

    def img_encoding(self, image_0, image_1):
        first = image_0.mean(dim=(1, 2, 3))
        second = image_1.mean(dim=(1, 2, 3))
        features = torch.stack((first, second), dim=1).unsqueeze(-1).expand(-1, -1, 4)
        rotary = (torch.ones(1, 1), torch.zeros(1, 1))
        return features, rotary

    def encode_tactile_images(self, images):
        return images.mean(dim=(2, 3, 4)).unsqueeze(-1).expand(-1, -1, 4)

    def time_embedd(self, t):
        return t.unsqueeze(-1).expand(-1, 4)

    def atten_forward(self, image, act, image_rotary_emb, t, tactile=None):
        del image_rotary_emb
        condition = image.mean(dim=(1, 2)) + t.mean(dim=1)
        if tactile is not None:
            condition = condition + tactile.mean(dim=(1, 2))
        velocity = self.alpha * act + condition[:, None, None]
        return image, velocity


class LinearVelocityDECO(nn.Module):
    def __init__(self, alpha: float):
        super().__init__()
        self.alpha = alpha

    def time_embedd(self, t):
        return torch.zeros(t.shape[0], 1, device=t.device, dtype=t.dtype)

    def atten_forward(self, image, act, image_rotary_emb, t, tactile=None):
        del image_rotary_emb, t, tactile
        return image, self.alpha * act


@pytest.fixture
def toy_inputs():
    torch.manual_seed(3)
    return {
        "images": torch.rand(2, 2, 3, 4, 4),
        "observation": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "tactile_images": torch.rand(2, 4, 3, 2, 2),
        "task_index": torch.tensor([0, 2]),
        "actions": torch.randn(2, 3, 2),
    }


def test_supported_modalities_and_context_ablation(toy_inputs) -> None:
    model = ToyDECO()
    context = build_condition_context(
        model,
        toy_inputs["images"],
        toy_inputs["observation"],
        tactile_images=toy_inputs["tactile_images"],
        task_index=toy_inputs["task_index"],
    )
    assert supported_modalities(model) == DECO_MODALITIES
    assert torch.count_nonzero(ablate_condition_context(context, "vision").image_features) == 0
    assert ablate_condition_context(context, "tactile").tactile_tokens is None
    assert torch.count_nonzero(
        ablate_condition_context(context, "language_prompt").task_embedding
    ) == 0
    assert torch.count_nonzero(ablate_condition_context(context, "state").state_embedding) == 0


def test_hutchinson_trace_is_exact_for_diagonal_linear_field() -> None:
    alpha = 0.3
    x = torch.randn(4, 5, 6)
    t = torch.zeros(4)
    velocity, trace = velocity_and_hutchinson_trace(
        lambda value, _: alpha * value,
        x,
        t,
        step_index=0,
        hutchinson_samples=2,
        hutchinson_seed=7,
    )
    torch.testing.assert_close(velocity, alpha * x)
    torch.testing.assert_close(trace, torch.full((4,), alpha * 5 * 6))


def test_euler_likelihood_has_correct_change_of_variables_sign() -> None:
    alpha = 0.2
    steps = 5
    actions = torch.tensor([[[1.0, -2.0], [0.5, 0.25]]])
    context = DECOConditionContext(
        image_features=torch.zeros(1, 1, 1),
        image_rotary_emb=(torch.zeros(1), torch.zeros(1)),
        state_embedding=None,
        tactile_tokens=None,
        task_embedding=None,
    )
    result = integrate_to_base_log_likelihood(
        LinearVelocityDECO(alpha),
        context,
        actions,
        num_steps=steps,
        ode_solver="euler",
    )
    expected_base = actions * (1.0 + alpha / steps) ** steps
    expected_divergence = torch.tensor([alpha * actions[0].numel()])
    torch.testing.assert_close(result.x_base, expected_base)
    torch.testing.assert_close(result.divergence_integral, expected_divergence)
    torch.testing.assert_close(
        result.log_likelihood,
        result.log_p_base + expected_divergence,
    )


@pytest.mark.parametrize("solver", ["euler", "fireflow"])
def test_paired_contributions_and_component_identity(toy_inputs, solver) -> None:
    model = ToyDECO().eval().requires_grad_(False)
    context = build_condition_context(
        model,
        toy_inputs["images"],
        toy_inputs["observation"],
        tactile_images=toy_inputs["tactile_images"],
        task_index=toy_inputs["task_index"],
    )
    full, ablated, contributions = compute_modality_contributions(
        model,
        context,
        toy_inputs["actions"],
        modalities=DECO_MODALITIES,
        num_steps=4,
        hutchinson_samples=2,
        hutchinson_seed=11,
        ode_solver=solver,
    )
    assert full.log_likelihood.shape == (2,)
    for modality in DECO_MODALITIES:
        result = ablated[modality]
        component_sum = (
            full.log_p_base
            - result.log_p_base
            + full.divergence_integral
            - result.divergence_integral
        )
        torch.testing.assert_close(contributions[modality], component_sum)
        assert torch.isfinite(contributions[modality]).all()


def test_predict_velocity_changes_for_each_ablation(toy_inputs) -> None:
    model = ToyDECO().eval()
    context = build_condition_context(
        model,
        toy_inputs["images"],
        toy_inputs["observation"],
        tactile_images=toy_inputs["tactile_images"],
        task_index=toy_inputs["task_index"],
    )
    t = torch.full((2,), 0.4)
    full = predict_velocity_with_context(model, context, toy_inputs["actions"], t)
    for modality in DECO_MODALITIES:
        removed = predict_velocity_with_context(
            model,
            ablate_condition_context(context, modality),
            toy_inputs["actions"],
            t,
        )
        assert not torch.equal(full, removed)
