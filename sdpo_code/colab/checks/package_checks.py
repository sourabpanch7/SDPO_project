"""Checks that need the pinned packages: MLflow round trip in a temporary mirrored store (C7) and real PEFT LoRA on the toy model (notebook cell 23).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import os
import tempfile
from pathlib import Path

from ..config import ENV_TRACKING_URI, resolve_config
from ..model import adapter_context, region_logits
from ..tracking import load_mlflow, log_tracking_record, point_mlflow_at, setup_tracking
from ..train import sdpo_group_loss
from ..verification import run_check, VERIFICATION_TABLE
from .model_checks import _require_torch, torch, TOY_MASK_ID, TOY_PAD_ID, TOY_VOCAB, ToyLM
from .train_checks import _toy_group


# Checks that need the pinned packages: MLflow logging against a temporary store (C7) and real PEFT LoRA on the
# toy model (C6-LORA). They touch nothing under BASE_PATH.


def check_tracking_round_trip() -> None:
    mlflow = load_mlflow()
    with tempfile.TemporaryDirectory() as workspace:
        config = resolve_config(base_path=Path(workspace, "base"), environ={})
        session = setup_tracking(config, environ={}, mlflow_module=mlflow, local_dir=Path(workspace, "local"),
                                 force_mirror=True)
        assert session.experiment_name == "sdpo_code"
        assert session.working_store_path != session.store_path and Path(session.store_path).is_file()
        assert ENV_TRACKING_URI not in os.environ or os.environ[ENV_TRACKING_URI] != session.tracking_uri
        artifact = Path(workspace, "metrics.json")
        artifact.write_text('{"pass_at_1": 0.25}')
        folder = Path(workspace, "adapter")
        folder.mkdir()
        (folder / "adapter_config.json").write_text("{}")
        record = {
            "run_name": "check-run", "tags": {"family": "check"}, "params": {"beta": 0.5},
            "metrics": {"pass_at_1": 0.25, "bad": float("nan"), "flag": True},
            "metric_series": {"loss": [(1, 0.7), (2, 0.5), (3, float("inf"))]}, "include_config": False,
        }
        ledger: list = []
        run_id = log_tracking_record(record, [artifact, (folder, "adapter")], session=session, ledger=ledger, mlflow_module=mlflow)
        again = log_tracking_record(record, [artifact], session=session, ledger=ledger, mlflow_module=mlflow)
        assert again == run_id and ledger[-1]["status"] == "ALREADY LOGGED", ledger
        forced = log_tracking_record(record, [artifact], session=session, ledger=ledger, mlflow_module=mlflow, relog=True)
        assert forced != run_id
        # the copy under BASE_PATH must hold the runs, since that is the file that persists on Drive
        reopened = mlflow.MlflowClient(tracking_uri=f"sqlite:///{Path(session.store_path).as_posix()}")
        run = reopened.get_run(run_id)
        assert run.data.metrics["pass_at_1"] == 0.25 and run.data.metrics["flag"] == 1.0
        assert run.data.params["beta"] == "0.5" and run.data.tags["metrics_skipped"] == "bad"
        history = reopened.get_metric_history(run_id, "loss")
        assert [(point.step, point.value) for point in history] == [(1, 0.7), (2, 0.5)]
        names = {item.path for item in reopened.list_artifacts(run_id)}
        assert {"metrics.json", "adapter"} <= names, names
        point_mlflow_at(mlflow, "sqlite:///" + Path(workspace, "unused.db").as_posix())


def check_peft_lora_on_toy() -> None:
    _require_torch()
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    torch.manual_seed(0)
    base = ToyLM(TOY_VOCAB)
    lora = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    group = _toy_group([1.0, 0.0, 0.0, 0.25], seed=11)
    common = dict(beta=0.5, reward_scale=1.0, t_min=0.1, mask_id=TOY_MASK_ID, pad_id=TOY_PAD_ID, device="cpu")
    x = torch.tensor([group["prompt_ids"] + group["completion_ids"][0]])
    with torch.no_grad():
        fresh = region_logits(lora, x, (x != TOY_PAD_ID).long(), 6, 10)
        with adapter_context(lora, False):
            reference = region_logits(lora, x, (x != TOY_PAD_ID).long(), 6, 10)
    assert torch.equal(fresh, reference), "a fresh adapter must leave the outputs unchanged"
    parameters = [p for p in lora.parameters() if p.requires_grad]
    assert parameters and all("lora_" in name for name, p in lora.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=5e-3)
    margins = []
    for step in range(20):
        optimizer.zero_grad()
        loss, stats = sdpo_group_loss(lora, group, generator=torch.Generator().manual_seed(step), **common)
        loss.backward()
        optimizer.step()
        margins.append(stats["implicit_margin"])
    _loss, final = sdpo_group_loss(lora, group, generator=torch.Generator().manual_seed(99), **common)
    assert final["implicit_margin"] > 0 and final["rank_correct"] == 1.0, (margins, final)
    with torch.no_grad(), adapter_context(lora, False):
        assert torch.equal(region_logits(lora, x, (x != TOY_PAD_ID).long(), 6, 10), reference)
    state = {name: value.clone() for name, value in get_peft_model_state_dict(lora).items()}
    other = get_peft_model(ToyLM(TOY_VOCAB), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    set_peft_model_state_dict(other, state)
    assert all(torch.equal(state[name], value) for name, value in get_peft_model_state_dict(other).items())


def run_package_checks() -> None:
    """Run the C7-TRACK and C6-LORA checks."""
    run_check("C7-TRACK", "MLflow round trip in a temporary mirrored store", "params, metrics, step series, file and folder "
              "artifacts; duplicate skipped; relog forces a new run; the BASE_PATH copy holds the runs",
              "mlflow.db", "every stage", check_tracking_round_trip)
    run_check("C6-LORA", "SDPO with real PEFT LoRA on the toy model", "fresh adapter = reference; 20 steps rank the best "
              "completion first; disable_adapter restores the base; state round trip", "peft", "T, E", check_peft_lora_on_toy)
    for row in VERIFICATION_TABLE[-2:]:
        print(f"{row['criterion']:<12} {row['status']:<8} {row['check']}" + (f" -> {row['detail']}" if row["detail"] else ""))
