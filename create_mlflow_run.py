"""Create the local MLflow SQLite DB and log the seed-averaged summary as a run."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "mlflow.db"
SUMMARY_PATH = ROOT / "average_seeds_summary.json"
EXPERIMENT_NAME = "SDPO"


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    now = datetime.now(timezone.utc)
    run_name = f"dna_{now.strftime('%d%m%Y%H%M%S')}"
    seeds = summary["seeds"]
    metrics = summary["metrics"]

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "seeds": ",".join(str(s) for s in seeds),
                "n_seeds": len(seeds),
                "metric_names": ",".join(metrics),
                "source_file": SUMMARY_PATH.name,
                "python_version": sys.version.split()[0],
            }
        )
        mlflow.set_tags(
            {
                "dataset": "dna",
                "experiment_family": "seed_average_summary",
                "aggregation": "mean_std_over_seeds",
                "run_timestamp_utc": now.isoformat(),
            }
        )

        for name, values in metrics.items():
            mlflow.log_metric(f"{name}_mean", values["mean"])
            mlflow.log_metric(f"{name}_std", values["std"])
            mlflow.log_metric(f"{name}_paper", values["paper"])
            mlflow.log_metric(f"{name}_delta_vs_paper", values["mean"] - values["paper"])
            for seed, value in values["per_seed"].items():
                mlflow.log_metric(f"{name}_per_seed", value, step=int(seed))

        mlflow.log_artifact(str(SUMMARY_PATH))
        print(f"experiment={EXPERIMENT_NAME} run_name={run_name} run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
