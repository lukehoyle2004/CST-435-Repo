"""Supabase access for the API tier -- the only module that talks to the database.

Writes use the service-role key (server-side only). Every function raises on
failure; api/main.py decides what a failure means for each endpoint (sampling
still answers, the audit endpoints return 503). ``configured()`` lets the API
run with no database at all (local demo, CI), reported honestly by /healthz.

Environment:
    SUPABASE_URL           https://<project-ref>.supabase.co
    SUPABASE_SERVICE_KEY   service-role key (secret)
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

from supabase import Client, create_client

_client: Optional[Client] = None

SAMPLE_COLS = "sample_id,model,run_name,seed,batch_size,idx,steps,pixel_sha256,thumb_b64,created_at"


def configured() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"))


def get_client() -> Client:
    global _client
    if not configured():
        raise RuntimeError("Supabase is not configured (SUPABASE_URL / SUPABASE_SERVICE_KEY unset)")
    if _client is None:
        _client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
    return _client


def ping() -> dict:
    if not configured():
        return {"ok": False, "configured": False, "latency_ms": None, "error": None}
    t0 = time.perf_counter()
    try:
        get_client().table("gs_runs").select("id").limit(1).execute()
        return {"ok": True, "configured": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "error": None}
    except Exception as exc:  # report the class, never the message (it can carry URLs)
        return {"ok": False, "configured": True, "latency_ms": None, "error": type(exc).__name__}


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def upsert_run(row: dict) -> None:
    get_client().table("gs_runs").upsert(row, on_conflict="run_name").execute()


def set_deployed(model: str, run_name: str) -> None:
    c = get_client()
    c.table("gs_runs").update({"is_deployed": False}).eq("model", model).neq("run_name", run_name).execute()
    c.table("gs_runs").update({"is_deployed": True}).eq("run_name", run_name).execute()


def list_runs() -> List[dict]:
    return get_client().table("gs_runs").select("*").order("created_at", desc=True).limit(100).execute().data


# ---------------------------------------------------------------------------
# samples + provenance_manifests
# ---------------------------------------------------------------------------
def insert_samples(samples: List[dict], manifests: List[dict]) -> None:
    """Insert sample rows, then their manifests (the FK needs the samples first)."""
    c = get_client()
    c.table("gs_samples").insert(samples).execute()
    c.table("provenance_manifests").insert(manifests).execute()


def recent_samples(limit: int = 50, model: Optional[str] = None) -> List[dict]:
    q = get_client().table("gs_samples").select(SAMPLE_COLS).eq("source", "api")
    if model:
        q = q.eq("model", model)
    return q.order("created_at", desc=True).limit(limit).execute().data


def get_sample(sample_id: str) -> Optional[dict]:
    rows = get_client().table("gs_samples").select(SAMPLE_COLS).eq("sample_id", sample_id).limit(1).execute().data
    return rows[0] if rows else None


def get_manifest(sample_id: str) -> Optional[dict]:
    rows = (get_client().table("provenance_manifests").select("manifest")
            .eq("sample_id", sample_id).limit(1).execute().data)
    return rows[0]["manifest"] if rows else None


def find_by_pixel_hash(pixel_sha256: str) -> List[dict]:
    return (get_client().table("gs_samples").select(SAMPLE_COLS)
            .eq("pixel_sha256", pixel_sha256).limit(20).execute().data)


def delete_samples(sample_ids: List[str]) -> None:
    """Used by the live round-trip test to clean up after itself."""
    get_client().table("gs_samples").delete().in_("sample_id", sample_ids).execute()
