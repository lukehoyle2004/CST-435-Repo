"""Make a recorded candidate run the deployed one.

    python -m scripts.promote vae-s0-ep40-z2
    python -m scripts.evaluate --ci-reference-only    # CI must check the newly deployed model

Copies models/candidates/<run>.pt over models/<model>.pt (byte-for-byte, so the
recorded sha256 still matches), flips ``is_deployed`` in docs/experiments/runs.json,
and points evaluation.json's ``models.<model>`` entry at that run's scores. The
previously deployed checkpoint is moved to models/candidates/ so it stays
re-evaluable. The API verifies the hash on its next start.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from src import checkpoints

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "docs" / "experiments" / "runs.json"
EVAL = ROOT / "docs" / "experiments" / "evaluation.json"
CAND = ROOT / "models" / "candidates"


def main(run_name: str) -> None:
    rows = json.loads(RUNS.read_text())
    new = next(r for r in rows if r["run_name"] == run_name)
    old = next(r for r in rows if r["model"] == new["model"] and r["is_deployed"])
    if new is old:
        print(f"{run_name} is already deployed")
        return
    deployed_path = checkpoints.VAE_PATH if new["model"] == "vae" else checkpoints.DDPM_PATH
    src = CAND / f"{run_name}.pt"
    if checkpoints.sha256_bytes(src.read_bytes()) != new["checkpoint_sha256"]:
        raise SystemExit(f"{src} does not match the recorded hash; not promoting")
    shutil.move(deployed_path, CAND / f"{old['run_name']}.pt")
    shutil.copyfile(src, deployed_path)
    old["is_deployed"], new["is_deployed"] = False, True
    RUNS.write_text(json.dumps(rows, indent=2) + "\n")
    if EVAL.exists():
        ev = json.loads(EVAL.read_text())
        if run_name in ev.get("vae_ablation", {}):
            ev["models"][new["model"]] = ev["vae_ablation"][run_name]
            EVAL.write_text(json.dumps(ev, indent=2) + "\n")
    print(f"deployed {new['model']}: {old['run_name']} -> {run_name}")


if __name__ == "__main__":
    main(sys.argv[1])
