"""Deploy the ShelfSense dashboard to a Hugging Face Docker Space.

Stages only the files the dashboard needs (code + small serving artifacts, NOT the
1.3M-row panel), then uploads. HF builds the Docker image server-side.

    uv run python scripts/deploy_hf.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = [
    "serving.parquet", "alerts.parquet", "latest_features.parquet", "segments.csv",
    "uplift.json", "uplift_by_item.csv", "forecast_metrics.json", "stockout_model.joblib",
]
DATA = ["stores.parquet", "metadata.json"]


def _token() -> str:
    path = Path.home() / ".cache" / "huggingface" / "token"
    if not path.exists():
        raise SystemExit("No HF token at ~/.cache/huggingface/token")
    return path.read_text().strip()


def main() -> None:
    api = HfApi(token=_token())
    user = api.whoami()["name"]
    repo_id = f"{user}/shelfsense"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy(ROOT / "deploy" / "Dockerfile", stage / "Dockerfile")
        shutil.copy(ROOT / "deploy" / "space_README.md", stage / "README.md")
        shutil.copy(ROOT / "pyproject.toml", stage / "pyproject.toml")
        shutil.copytree(ROOT / "src", stage / "src", ignore=ignore)
        shutil.copytree(ROOT / "dashboard", stage / "dashboard", ignore=ignore)
        (stage / "artifacts").mkdir()
        for a in ARTIFACTS:
            shutil.copy(ROOT / "artifacts" / a, stage / "artifacts" / a)
        (stage / "data" / "processed").mkdir(parents=True)
        for d in DATA:
            shutil.copy(ROOT / "data" / "processed" / d, stage / "data" / "processed" / d)

        api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="space",
                          commit_message="Deploy ShelfSense dashboard")

    slug = repo_id.replace("/", "-").lower()
    print(f"[deploy] pushed → https://huggingface.co/spaces/{repo_id}")
    print(f"[deploy] live (after build) → https://{slug}.hf.space")


if __name__ == "__main__":
    main()
