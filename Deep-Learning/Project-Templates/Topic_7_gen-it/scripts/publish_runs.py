"""Copy docs/experiments/runs.json (and the FID/IS results) into Supabase gs_runs.

    python -m scripts.publish_runs

Idempotent: rows are upserted by run_name, and the deployed flag is set from the
repo record, so re-running after a new training run or evaluation just syncs.
Needs SUPABASE_URL and SUPABASE_SERVICE_KEY (in .env).
"""
from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from api import db  # noqa: E402  (after load_dotenv, so the client sees the keys)

COLS = ("run_name", "model", "seed", "lr", "batch_size", "epochs", "n_params", "metrics", "loss_history",
        "checkpoint_sha256", "train_seconds")


def main() -> None:
    runs = json.loads((ROOT / "docs/experiments/runs.json").read_text())
    ev_path = ROOT / "docs/experiments/evaluation.json"
    ev_all = json.loads(ev_path.read_text()) if ev_path.exists() else {}
    # deployed models first, then the VAE latent-size ablation (same evaluation, same n)
    scored = list(ev_all.get("vae_ablation", {}).values()) + list(ev_all.get("models", {}).values())
    by_run = {r["run_name"]: r for r in scored if "run_name" in r}
    for r in runs:
        row = {k: r[k] for k in COLS}
        if r["run_name"] in by_run:
            e = by_run[r["run_name"]]
            row |= {"fid": e["fid"], "fid_lo": e["fid_ci"][0], "fid_hi": e["fid_ci"][1],
                    "isc": e["isc"], "isc_lo": e["isc_ci"][0], "isc_hi": e["isc_ci"][1],
                    "eval_n_samples": json.loads(ev_path.read_text())["n_samples"]}
        db.upsert_run(row)
        print(f"upserted {r['run_name']}")
    for r in runs:
        if r["is_deployed"]:
            db.set_deployed(r["model"], r["run_name"])
            print(f"deployed: {r['model']} -> {r['run_name']}")


if __name__ == "__main__":
    main()
