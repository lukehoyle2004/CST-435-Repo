"""C2PA-style provenance manifests: build, sign (Ed25519), verify.

Every image the API generates gets a manifest modelled on a C2PA claim: a
``claim_generator``, a hard binding to the asset (the sha256 of its exact
pixels), and assertions -- a ``c2pa.actions`` entry saying the image was
*created* by a trained algorithm (the IPTC ``trainedAlgorithmicMedia`` source
type), plus GenStudio assertions naming the model, the checkpoint hash and the
sampling parameters. The whole claim is signed with the service's Ed25519 key.

What a valid signature proves, and what it does not, is written up in the README
("What the manifest proves"). In short: it proves THIS service, holding THIS
key, issued THIS claim about an image with THIS hash, and that nobody has edited
the claim since. It does not prove the claim is true beyond that, and it says
nothing about a copy of the image whose pixels changed by one bit -- the binding
breaks, it does not bend.

Why not real C2PA: the c2pa SDK embeds the manifest inside a JPEG/PNG container
with an X.509 certificate chain. GenStudio stores manifests in a database keyed
by sample_id instead of in the file (the pixels are never stored at all), and
signs with a bare key whose public half the API publishes at /provenance/public_key.
The JSON structure follows the C2PA claim so the move to the SDK is mechanical.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

MANIFEST_VERSION = "genstudio-c2pa-style/1"
CLAIM_GENERATOR = "GenStudio/1.0 (FastAPI on Render; models: VAE, DDPM)"
DIGITAL_SOURCE_TYPE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
SIGNING_KEY_ENV = "GENSTUDIO_SIGNING_KEY"

REQUIRED_TOP = ("manifest_version", "claim_generator", "sample_id", "created_at", "asset", "assertions", "signature")


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------
def load_signing_key() -> tuple[Ed25519PrivateKey, bool]:
    """The service key from GENSTUDIO_SIGNING_KEY (base64 of the 32 raw private bytes).

    Returns ``(key, persistent)``. Without the variable an ephemeral key is
    generated: manifests still verify within this process, but not after a
    restart, and ``persistent`` is False so /healthz and the UI can say so.
    """
    raw = os.environ.get(SIGNING_KEY_ENV)
    if raw:
        return Ed25519PrivateKey.from_private_bytes(base64.b64decode(raw)), True
    return Ed25519PrivateKey.generate(), False


def public_key_b64(key: Ed25519PrivateKey | Ed25519PublicKey) -> str:
    pub = key.public_key() if isinstance(key, Ed25519PrivateKey) else key
    return base64.b64encode(pub.public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")


def key_id(pub_b64: str) -> str:
    """A short, stable name for a public key: the first 16 hex chars of its sha256."""
    return hashlib.sha256(base64.b64decode(pub_b64)).hexdigest()[:16]


def new_key_b64() -> str:
    """Generate a value for GENSTUDIO_SIGNING_KEY (printed by scripts/new_signing_key.py)."""
    from cryptography.hazmat.primitives.serialization import NoEncryption, PrivateFormat
    k = Ed25519PrivateKey.generate()
    return base64.b64encode(k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())).decode("ascii")


# ---------------------------------------------------------------------------
# build / sign / verify
# ---------------------------------------------------------------------------
def canonical(claim: Dict[str, Any]) -> bytes:
    """The exact bytes that are signed: JSON with sorted keys, no whitespace, no signature."""
    body = {k: v for k, v in claim.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def build_manifest(
    *,
    model: str,
    pixel_sha256: str,
    thumb_sha256: str,
    width: int,
    height: int,
    run_name: str,
    checkpoint_sha256: str,
    seed: int,
    batch_size: int,
    index: int,
    steps: Optional[int],
    key: Ed25519PrivateKey,
    sample_id: Optional[str] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble and sign the manifest for one generated image."""
    claim: Dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "claim_generator": CLAIM_GENERATOR,
        "sample_id": sample_id or str(uuid.uuid4()),
        "created_at": created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "asset": {
            "format": "image/x-gray8",
            "width": width,
            "height": height,
            "hash_alg": "sha256",
            "pixel_sha256": pixel_sha256,
            "thumbnail_sha256": thumb_sha256,
        },
        "assertions": [
            {"label": "c2pa.actions", "data": {"actions": [{
                "action": "c2pa.created",
                "digitalSourceType": DIGITAL_SOURCE_TYPE,
                "softwareAgent": f"GenStudio {model.upper()}",
            }]}},
            {"label": "genstudio.model", "data": {
                "model": model, "run_name": run_name, "checkpoint_sha256": checkpoint_sha256,
            }},
            {"label": "genstudio.sampling", "data": {
                "seed": seed, "batch_size": batch_size, "index": index, "steps": steps,
            }},
        ],
    }
    pub = public_key_b64(key)
    claim["signature"] = {
        "alg": "Ed25519",
        "public_key": pub,
        "key_id": key_id(pub),
        "value": base64.b64encode(key.sign(canonical(claim))).decode("ascii"),
    }
    return claim


def assertion(manifest: Dict[str, Any], label: str) -> Dict[str, Any]:
    for a in manifest.get("assertions", []):
        if a.get("label") == label:
            return a["data"]
    raise KeyError(label)


def schema_errors(manifest: Dict[str, Any]) -> list[str]:
    """Structural checks (the manifest-schema test runs these). Empty list = well-formed."""
    errs = [f"missing field: {k}" for k in REQUIRED_TOP if k not in manifest]
    if errs:
        return errs
    if manifest["manifest_version"] != MANIFEST_VERSION:
        errs.append("unknown manifest_version")
    a = manifest["asset"]
    for k in ("pixel_sha256", "thumbnail_sha256"):
        v = a.get(k, "")
        if not (isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)):
            errs.append(f"asset.{k} is not a sha256 hex digest")
    labels = [x.get("label") for x in manifest["assertions"]]
    for need in ("c2pa.actions", "genstudio.model", "genstudio.sampling"):
        if need not in labels:
            errs.append(f"missing assertion: {need}")
    if "c2pa.actions" in labels:
        acts = assertion(manifest, "c2pa.actions")["actions"]
        if not acts or acts[0].get("digitalSourceType") != DIGITAL_SOURCE_TYPE:
            errs.append("c2pa.actions does not declare trainedAlgorithmicMedia")
    sig = manifest["signature"]
    if sig.get("alg") != "Ed25519" or not sig.get("value") or not sig.get("public_key"):
        errs.append("signature block incomplete")
    try:
        uuid.UUID(manifest["sample_id"])
    except (ValueError, TypeError):
        errs.append("sample_id is not a UUID")
    return errs


def verify_signature(manifest: Dict[str, Any], trusted_public_key_b64: Optional[str] = None) -> bool:
    """True iff the signature is valid over the canonical claim.

    With ``trusted_public_key_b64`` the manifest must also have been signed by
    that key -- otherwise anyone could sign a forged claim with their own key and
    embed it. Without it, only internal consistency is checked.
    """
    sig = manifest.get("signature") or {}
    pub_b64 = sig.get("public_key", "")
    if trusted_public_key_b64 is not None and pub_b64 != trusted_public_key_b64:
        return False
    try:
        pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(pub_b64))
        pub.verify(base64.b64decode(sig.get("value", "")), canonical(manifest))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False
