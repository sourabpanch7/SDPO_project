"""C-006 checks on a toy policy (notebook cell 16).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import contextlib
import math
from collections.abc import Sequence
from typing import Any

from ..config import TrainingConfig
from ..train import (
    build_training_groups, completion_logprob, lr_multiplier, sample_group_masks, sdpo_group_loss,
    training_group_order,
)
from ..verification import run_check, VERIFICATION_TABLE
from .model_checks import _require_torch, nn, torch, TOY_MASK_ID, TOY_PAD_ID, TOY_VOCAB, ToyLM


if torch is not None:

    class ToyAdapterHead(nn.Module):
        """lm_head plus a trainable bias that a disable_adapter() context switches off (a stand-in for LoRA)."""

        def __init__(self, head: nn.Module, vocab: int) -> None:
            super().__init__()
            self.head = head
            self.delta = nn.Parameter(torch.zeros(vocab))
            self.enabled = True

        def forward(self, hidden):
            output = self.head(hidden)
            return output + self.delta if self.enabled else output

    class ToyPolicy(nn.Module):
        def __init__(self, base: "ToyLM") -> None:
            super().__init__()
            self.model = base.model
            self.lm_head = ToyAdapterHead(base.lm_head, TOY_VOCAB)
            for parameter in base.parameters():
                parameter.requires_grad_(False)

        @contextlib.contextmanager
        def disable_adapter(self):
            self.lm_head.enabled = False
            try:
                yield
            finally:
                self.lm_head.enabled = True


def _toy_group(rewards: Sequence[float], seed: int = 3) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    return {"task_id": "Toy/0", "prompt_ids": torch.randint(1, TOY_MASK_ID, (6,), generator=generator).tolist(),
            "completion_ids": torch.randint(1, TOY_MASK_ID, (len(rewards), 10), generator=generator).tolist(),
            "rewards": list(rewards)}


def check_sdpo_loss() -> None:
    _require_torch()
    torch.manual_seed(0)
    policy = ToyPolicy(ToyLM(TOY_VOCAB))
    common = dict(beta=0.5, reward_scale=1.0, t_min=0.1, mask_id=TOY_MASK_ID, pad_id=TOY_PAD_ID, device="cpu")
    group = _toy_group([1.0, 0.0, 0.5, 0.0])
    loss, stats = sdpo_group_loss(policy, group, generator=torch.Generator().manual_seed(7), **common)
    target = torch.softmax(torch.tensor(group["rewards"]), 0)
    expected = float(torch.sum(target * torch.log(target * len(target))))
    assert math.isclose(float(loss), expected, rel_tol=1e-5), (float(loss), expected)
    assert stats["log_ratio_mean"] == 0.0 and 0.1 <= stats["t"] <= 1.0
    assert math.isclose(stats["cross_entropy"] - float(loss), float(-(target * target.log()).sum()), rel_tol=1e-5)
    loss.backward()
    with torch.no_grad():
        policy.lm_head.delta -= 5.0 * policy.lm_head.delta.grad
    _after, moved = sdpo_group_loss(policy, group, generator=torch.Generator().manual_seed(7), **common)
    assert moved["implicit_margin"] > 0 and moved["rank_correct"] == 1.0, moved
    uniform_loss, _ = sdpo_group_loss(ToyPolicy(ToyLM(TOY_VOCAB)), _toy_group([0.5, 0.5]),
                                      generator=torch.Generator().manual_seed(1), **common)
    assert abs(float(uniform_loss)) < 1e-7
    # only masked positions count
    x0 = torch.tensor([group["prompt_ids"] + group["completion_ids"][0]])
    masked = torch.zeros(1, 10, dtype=torch.bool)
    masked[0, 4] = True
    x_t = x0.clone()
    x_t[0, 6 + 4] = TOY_MASK_ID
    with torch.no_grad():
        value = completion_logprob(policy, x_t, x0, masked, 6, TOY_PAD_ID)
        full = policy.lm_head(policy.model(input_ids=x_t, attention_mask=(x_t != TOY_PAD_ID).long(), is_causal=False).last_hidden_state)
        manual = torch.log_softmax(full[0, 6 + 4 - 1].float(), -1)[x0[0, 10]]
    assert torch.allclose(value, manual.reshape(1), atol=1e-5)
    t, masks = sample_group_masks(3, 5, 0.1, torch.Generator().manual_seed(0))
    assert masks.any(dim=1).all() and 0.1 <= t <= 1.0


def check_training_schedule() -> None:
    order = training_group_order(5, 3, 0)
    assert len(order) == 15 and all(sorted(order[i * 5 : (i + 1) * 5]) == list(range(5)) for i in range(3))
    assert order == training_group_order(5, 3, 0) and order != training_group_order(5, 3, 1)
    factors = [lr_multiplier(step, warmup=2, total=10, min_ratio=0.1) for step in range(10)]
    assert factors[0] == 0.5 and factors[1] == 1.0 and math.isclose(factors[-1], 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 7 / 8)))
    assert all(later <= earlier + 1e-12 for earlier, later in zip(factors[1:], factors[2:]))
    groups, counts = build_training_groups(
        [{"task_id": "a", "rewards": [1, 0], "prompt_ids": [1], "completion_ids": [[2], [3]]},
         {"task_id": "b", "rewards": [0, 0], "prompt_ids": [1], "completion_ids": [[2], [3]]},
         {"task_id": "c", "skipped": "prompt_too_long"}], TrainingConfig())
    assert [g["task_id"] for g in groups] == ["a"] and counts == {"used": 1, "uniform_reward": 1, "skipped_prompt": 1}


def run_train_checks() -> None:
    """Run the C6 checks."""
    run_check("C6-LOSS", "SDPO group loss on a toy policy", "KL(target||uniform) at init; one step raises the best "
              "completion's implicit reward; masked tokens only", "sdpo_group_loss", "T", check_sdpo_loss)
    run_check("C6-SCHED", "group order, LR schedule, group filter", "per-epoch permutations; warmup then cosine to the floor; "
              "uniform groups dropped", "train_sdpo", "T", check_training_schedule)
    for row in VERIFICATION_TABLE[-2:]:
        print(f"{row['criterion']:<12} {row['status']:<8} {row['check']}" + (f" -> {row['detail']}" if row["detail"] else ""))
