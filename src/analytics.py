"""Read actual training evaluation artifacts and summarize real app history."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "model" / "evaluation.json"


def load_evaluation_metrics(metrics_path=METRICS_PATH):
    path = Path(metrics_path)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def summarize_predictions(records):
    total = len(records)
    healthy = sum(record["predicted_label"] == "Healthy" for record in records)
    suspected = total - healthy
    return {
        "total": total,
        "healthy": healthy,
        "suspected": suspected,
        "healthy_share": healthy / total if total else 0.0,
        "suspected_share": suspected / total if total else 0.0,
    }
