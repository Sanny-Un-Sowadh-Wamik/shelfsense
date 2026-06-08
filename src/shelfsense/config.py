"""Central configuration for ShelfSense.

Everything that varies between a laptop dev run and a deployed demo lives here,
driven by ``SHELFSENSE_*`` environment variables (or a local ``.env``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]  # repo root: 06-shelfsense/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SHELFSENSE_", env_file=".env", extra="ignore"
    )

    # --- paths ---
    root: Path = ROOT
    data_raw: Path = ROOT / "data" / "raw"
    data_processed: Path = ROOT / "data" / "processed"
    artifacts: Path = ROOT / "artifacts"

    # --- data source ladder ---
    # "auto" tries a real source (rossmann -> uci) then falls back to synthetic.
    # Default is "synthetic" so a fresh clone runs instantly & offline.
    dataset: str = "synthetic"  # auto | synthetic | rossmann | uci
    force_synthetic: bool = False

    # --- synthetic panel parameters (store x item x day) ---
    n_stores: int = 20
    n_items: int = 60
    start: date = date(2021, 1, 1)
    end: date = date(2023, 12, 31)
    seed: int = 7

    # --- modeling ---
    horizon: int = 14   # forecast horizon, days
    val_folds: int = 3  # walk-forward validation folds

    # --- weather (open-meteo archive API, no key required) ---
    weather_enabled: bool = True
    melb_lat: float = -37.8136
    melb_lon: float = 144.9631

    # --- llm briefing layer ---
    anthropic_api_key: str | None = None
    # Haiku 4.5 is the cost-sensible default for an always-on demo briefing;
    # bump to "claude-opus-4-8" for richer narrative when it matters.
    claude_model: str = "claude-haiku-4-5-20251001"

    def ensure_dirs(self) -> None:
        for p in (self.data_raw, self.data_processed, self.artifacts):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
