"""Build the ShelfSense dataset: pick a source, write processed parquet + metadata.

    uv run python scripts/build_dataset.py                 # synthetic (default)
    uv run python scripts/build_dataset.py --source auto    # real if reachable, else synthetic
    uv run python scripts/build_dataset.py --source uci     # UCI Online Retail II (no auth)
"""

from __future__ import annotations

import argparse
import json

from shelfsense.config import settings
from shelfsense.data.load import load


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the ShelfSense dataset.")
    ap.add_argument("--source", default=None,
                    help="synthetic | uci | rossmann | auto (default: settings.dataset)")
    args = ap.parse_args()

    if args.source:
        settings.dataset = args.source
    settings.ensure_dirs()

    ds = load(settings)
    out = settings.data_processed
    ds.panel.to_parquet(out / "panel.parquet", index=False)
    ds.stores.to_parquet(out / "stores.parquet", index=False)
    ds.items.to_parquet(out / "items.parquet", index=False)
    (out / "metadata.json").write_text(json.dumps(ds.meta, indent=2, default=str))

    # Small committed sample so the repo demos even before a full build.
    sample = ds.panel.head(50_000)
    sample.to_parquet(out / "sample_panel.parquet", index=False)

    print(f"[build] source={ds.meta['source']} real={ds.meta['data_is_real']} "
          f"rows={ds.meta['n_rows']:,} stores={ds.meta['n_stores']} items={ds.meta['n_items']}")
    print(f"[build] {ds.meta['date_start']} → {ds.meta['date_end']}  wrote → {out}")


if __name__ == "__main__":
    main()
