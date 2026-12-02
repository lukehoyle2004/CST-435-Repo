"""Print a fresh Ed25519 key for GENSTUDIO_SIGNING_KEY.

    python -m scripts.new_signing_key

Put the value in .env (local) and in the Render service's environment (secret).
Keep it stable: changing it means every manifest issued before the change no
longer counts as "signed by this service". Never commit it.
"""
from shared.provenance import key_id, new_key_b64, public_key_b64, load_signing_key
import os

if __name__ == "__main__":
    k = new_key_b64()
    os.environ["GENSTUDIO_SIGNING_KEY"] = k
    pub = public_key_b64(load_signing_key()[0])
    print(f"GENSTUDIO_SIGNING_KEY={k}")
    print(f"# public key {pub}  (key id {key_id(pub)})")
