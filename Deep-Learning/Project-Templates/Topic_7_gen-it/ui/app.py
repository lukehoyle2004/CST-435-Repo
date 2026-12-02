"""GenStudio UI -- Cloud #1 (Streamlit Community Cloud).

A thin client. Every image comes from the FastAPI service as a base64 PNG; the
UI has no torch, no model code and no write access to anything. Its one direct
database read is the Sample Audit tab, which queries Supabase with the public
anon key (the manifests are public by design and hold no pixels), then asks the
API to verify -- and optionally re-generate -- the sample it names.

Secrets (.streamlit/secrets.toml):
    API_URL            https://<service>.onrender.com
    SUPABASE_URL       https://<ref>.supabase.co
    SUPABASE_ANON_KEY  the anon key (safe in a browser)
"""
from __future__ import annotations

import base64
import json
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="GenStudio", page_icon="🧪", layout="wide")

API_URL = st.secrets.get("API_URL", "http://localhost:8000").rstrip("/")
ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class ApiError(Exception):
    """Raised after the error is shown; tab_guard() swallows it so other tabs still render."""


def api(method: str, path: str, timeout: int = 180, **kw):
    """Call the API; a Render cold start can take a minute, so the timeout is generous."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kw)
    except requests.RequestException as exc:
        st.error(f"The API did not answer ({type(exc).__name__}). On Render's free tier the first "
                 "request after idling wakes the service; try again in a minute.")
        raise ApiError from exc
    if r.status_code >= 400:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"{r.status_code}: {detail}")
        raise ApiError
    return r


@contextmanager
def tab_guard():
    """Every tab's code runs on every rerun, so a failure must end only its own tab, never
    the script (st.stop() in one tab would blank every tab after it)."""
    try:
        yield
    except ApiError:
        pass


def img(b64: str) -> bytes:
    return base64.b64decode(b64)


@st.cache_resource
def supabase_anon():
    if "SUPABASE_URL" not in st.secrets or "SUPABASE_ANON_KEY" not in st.secrets:
        return None
    from supabase import create_client
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_ANON_KEY"])


def gallery(samples: list[dict], cols: int = 8, width: int = 84) -> None:
    rows = [samples[i:i + cols] for i in range(0, len(samples), cols)]
    for row in rows:
        cs = st.columns(cols)
        for c, s in zip(cs, row):
            c.image(img(s["image_png"]), width=width, caption=s["sample_id"][:8])


def thumb_array(thumb_b64: str):
    """The 49 stored thumbnail bytes as a 7x7 uint8 array (st.image renders arrays directly)."""
    import numpy as np
    return np.frombuffer(base64.b64decode(thumb_b64), dtype=np.uint8).reshape(7, 7)


def show_sample_run(resp: dict, label: str) -> None:
    st.caption(f"run `{resp['run_name']}` · checkpoint `{resp['checkpoint_sha256'][:12]}…` · seed {resp['seed']}"
               + (f" · {resp['steps']} steps" if resp.get("steps") else "")
               + f" · {resp['latency_ms']:.0f} ms of model time")
    if not resp["logged"]:
        st.warning("The sample store is unreachable: these images and their signed manifests exist only "
                   "in this response and will not appear in Sample Audit.")
    gallery(resp["samples"])
    with st.expander(f"Provenance manifest of the first {label} sample"):
        st.json(resp["samples"][0]["manifest"])


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------
st.title("🧪 GenStudio")
st.caption("Two generative models, one dataset, and a signed provenance record for every image. "
           "Streamlit (this page) → FastAPI on Render (models + signing) → Supabase (hashes, thumbnails, manifests).")

tabs = st.tabs(["Concepts", "Sample from VAE", "Sample from DDPM", "Reconstruct",
                "Evaluation", "Sample Audit", "Provenance & Model Card"])

# --- Concepts ---------------------------------------------------------------
with tabs[0], tab_guard():
    st.header("Two ways to model p(x)")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Variational autoencoder")
        st.markdown(
            "An encoder maps an image to a Gaussian **q(z|x)** over a 4-dimensional latent; a decoder maps "
            "**z** back to pixel probabilities. Training maximises the **ELBO**:")
        st.latex(r"\log p_\theta(x) \ge \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - "
                 r"\mathrm{KL}(q_\phi(z|x)\,\|\,\mathcal{N}(0,I))")
        st.markdown("The first term rewards faithful reconstructions; the KL term keeps the latent close to "
                    "N(0, I), so that sampling **z ~ N(0, I)** and decoding gives plausible images. "
                    "One decoder pass per image.")
    with c2:
        st.subheader("Denoising diffusion (DDPM)")
        st.markdown("A fixed **forward process** adds Gaussian noise over T = 400 steps until nothing is left; "
                    "a U-Net learns the **reverse process** by predicting the noise that was added:")
        st.latex(r"x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad "
                 r"L_\text{simple} = \mathbb{E}_{t,\epsilon}\,\|\epsilon - \epsilon_\theta(x_t, t)\|^2")
        st.markdown("Sampling starts from pure noise and denoises step by step: slower, but sharper. "
                    "The full derivations are in `docs/THEORY.md`.")
    st.subheader("The forward process, live")
    fseed = st.number_input("Seed", 0, 10_000, 0, key="fwd_seed")
    if st.button("Show x_t at increasing t"):
        fp = api("POST", "/forward_process", params={"seed": fseed, "n": 4}).json()
        for f in fp["frames"]:
            st.image(img(f["grid_png"]), caption=f"t = {f['t']} of {fp['T']}   ᾱ_t = {f['alpha_bar']}")

# --- Sample from VAE --------------------------------------------------------
with tabs[1], tab_guard():
    st.header("Sample from the VAE prior")
    c1, c2 = st.columns(2)
    vseed = c1.number_input("Seed", 0, 2**31 - 1, 0, key="vae_seed")
    vn = c2.slider("Images", 1, 64, 32, key="vae_n")
    if st.button("Sample", key="vae_go"):
        st.session_state["vae_resp"] = api("POST", "/sample_vae", json={"seed": vseed, "n": vn}).json()
    if "vae_resp" in st.session_state:
        show_sample_run(st.session_state["vae_resp"], "VAE")

# --- Sample from DDPM -------------------------------------------------------
with tabs[2], tab_guard():
    st.header("Sample from the DDPM reverse process")
    c1, c2, c3 = st.columns(3)
    dseed = c1.number_input("Seed", 0, 2**31 - 1, 0, key="ddpm_seed")
    dn = c2.slider("Images", 1, 32, 16, key="ddpm_n")
    dsteps = c3.select_slider("Reverse steps", [10, 25, 50, 100, 200, 400], 50, key="ddpm_steps")
    traj = st.checkbox("Show the reverse chain (first 8 images)", value=True)
    st.caption("Same seed, same images: every random draw comes from one seeded generator. "
               "More steps = sharper, but slower (the API runs on a fraction of one CPU).")
    if st.button("Sample", key="ddpm_go"):
        with st.spinner("Denoising…"):
            st.session_state["ddpm_resp"] = api("POST", "/sample_ddpm", timeout=300, json={
                "seed": dseed, "n": dn, "steps": dsteps, "trajectory": traj}).json()
    if "ddpm_resp" in st.session_state:
        r = st.session_state["ddpm_resp"]
        if r.get("trajectory"):
            for t in r["trajectory"]:
                st.image(img(t["grid_png"]), width=8 * 56, caption=f"reverse step {t['step']} (≈ t/T = {t['t_fraction']})")
        show_sample_run(r, "DDPM")

# --- Reconstruct ------------------------------------------------------------
with tabs[3], tab_guard():
    st.header("VAE reconstructions")
    st.caption("Fresh inputs are encoded to the posterior mean and decoded. The DDPM has no compact "
               "encoder, so this tab is VAE-only: it shows how much of an image survives a 4-number bottleneck.")
    c1, c2, c3 = st.columns(3)
    rseed = c1.number_input("Seed", 0, 1_000_000, 0, key="rec_seed")
    rn = c2.slider("Images", 1, 32, 16, key="rec_n")
    cls = c3.selectbox("Class", ["any", "horizontal", "vertical", "diagonal", "block"])
    if st.button("Reconstruct"):
        body = {"seed": rseed, "n": rn}
        if cls != "any":
            body["true_class"] = ["horizontal", "vertical", "diagonal", "block"].index(cls)
        st.session_state["rec"] = api("POST", "/reconstruct", json=body).json()
    if "rec" in st.session_state:
        rec = st.session_state["rec"]
        st.metric("Mean per-pixel MSE", f"{rec['mean_recon_mse']:.4f}")
        for i in range(0, len(rec["pairs"]), 8):
            chunk = rec["pairs"][i:i + 8]
            cs = st.columns(8)
            for c, p in zip(cs, chunk):
                c.image(img(p["input_png"]), width=64, caption="input")
            cs = st.columns(8)
            for c, p in zip(cs, chunk):
                c.image(img(p["recon_png"]), width=64, caption=f"mse {p['recon_mse']:.3f}")

# --- Evaluation -------------------------------------------------------------
with tabs[4], tab_guard():
    st.header("Evaluation: FID, Inception Score, and a side-by-side gallery")
    ev = api("GET", "/evaluation").json()
    e = ev.get("evaluation")
    if e:
        st.caption(f"{e['n_samples']} generated vs {e['n_real']} held-out real images · torch-fidelity "
                   f"{e['torch_fidelity_version']} · intervals: {e['bootstrap']['n_resamples']}-resample bootstrap, 95%")
        table = pd.DataFrame([{
            "model": name, "FID ↓": r["fid"], "FID 95% CI": f"[{r['fid_ci'][0]:.1f}, {r['fid_ci'][1]:.1f}]",
            "IS ↑": r["isc"], "IS 95% CI": f"[{r['isc_ci'][0]:.2f}, {r['isc_ci'][1]:.2f}]",
            "sampling ms / image": r.get("ms_per_image"),
        } for name, r in e["models"].items()])
        st.dataframe(table, hide_index=True, width="stretch")
        st.info(e.get("reading", ""))
    else:
        st.warning("No evaluation recorded yet (run scripts/evaluate.py).")
    st.subheader("Side by side: 64 samples each, seed 0")
    deployed = {r["model"]: r["run_name"] for r in ev["runs"] if r.get("is_deployed")}
    gdir = ROOT / "docs" / "experiments" / "galleries"
    cv, cd = st.columns(2)
    for col, model, label in ((cv, "vae", "VAE (prior samples)"), (cd, "ddpm", "DDPM (100 steps)")):
        path = gdir / f"{deployed.get(model, '')}-samples.png"
        if path.exists():
            col.image(str(path), caption=f"{label} · {deployed[model]}", width="stretch")
    recon = gdir / f"{deployed.get('vae', '')}-reconstructions.png"
    if recon.exists():
        st.image(str(recon), caption="VAE reconstructions of held-out images: rows 1-4 inputs, rows 5-8 reconstructions",
                 width=480)
    st.caption("These galleries were rendered by scripts/train.py from the deployed checkpoints. "
               "The button below generates a fresh comparison through the live API.")
    if st.button("Generate a live comparison (16 each)"):
        st.session_state["cmp"] = (api("POST", "/sample_vae", json={"seed": 0, "n": 16}).json(),
                                   api("POST", "/sample_ddpm", timeout=300, json={"seed": 0, "n": 16, "steps": 100}).json())
    if "cmp" in st.session_state:
        cv, cd = st.columns(2)
        with cv:
            st.markdown("**VAE**")
            gallery(st.session_state["cmp"][0]["samples"], cols=4, width=72)
        with cd:
            st.markdown("**DDPM (100 steps)**")
            gallery(st.session_state["cmp"][1]["samples"], cols=4, width=72)
    st.subheader("Training runs")
    st.caption(f"source: {ev['runs_source']}")
    runs = pd.DataFrame(ev["runs"])
    if not runs.empty:
        keep = [c for c in ("run_name", "model", "seed", "latent_dim", "epochs", "lr", "n_params", "cpu_seconds",
                            "is_deployed", "fid", "isc") if c in runs.columns]
        st.dataframe(runs[keep], hide_index=True, width="stretch")
        curves = {r["run_name"]: r["loss_history"] for r in ev["runs"] if r.get("loss_history")}
        for model in ("vae", "ddpm"):
            sel = {k: v for k, v in curves.items() if k.startswith(model)}
            if sel:
                st.markdown(f"**{model.upper()} training loss per epoch**")
                st.line_chart(pd.DataFrame({k: pd.Series(v) for k, v in sel.items()}))

# --- Sample Audit -----------------------------------------------------------
with tabs[5], tab_guard():
    st.header("Sample Audit")
    st.caption("Every sample the API has generated, as Supabase stores it: a pixel hash and a 7×7 thumbnail. "
               "Pick one to fetch its signed manifest and verify it.")
    sb = supabase_anon()
    model_filter = st.radio("Model", ["all", "vae", "ddpm"], horizontal=True)
    if sb is not None:
        q = sb.table("gs_samples").select("sample_id,model,run_name,seed,batch_size,idx,steps,pixel_sha256,thumb_b64,created_at").eq("source", "api")
        if model_filter != "all":
            q = q.eq("model", model_filter)
        rows = q.order("created_at", desc=True).limit(100).execute().data
        st.caption("read directly from Supabase with the anon key")
    else:
        params = {"limit": 100} | ({"model": model_filter} if model_filter != "all" else {})
        rows = api("GET", "/samples", params=params).json()
        st.caption("read through the API (no Supabase anon key configured)")
    if not rows:
        st.info("No samples yet: generate some in the sampling tabs.")
    else:
        df = pd.DataFrame(rows)
        st.dataframe(df.drop(columns=["thumb_b64"]), hide_index=True, width="stretch", height=240)
        pick = st.selectbox("Sample", df["sample_id"], format_func=lambda s: f"{s}  ({df.set_index('sample_id').loc[s, 'model']})")
        reproduce = st.checkbox("Re-generate it from the manifest and compare hashes", value=True)
        if st.button("Audit"):
            st.session_state["audit"] = api("GET", f"/samples/{pick}", timeout=300, params={"reproduce": reproduce}).json()
        if "audit" in st.session_state:
            a = st.session_state["audit"]
            v = a["verification"]
            c1, c2 = st.columns([1, 2])
            with c1:
                st.image(thumb_array(a["sample"]["thumb_b64"]), width=112, clamp=True,
                         caption="stored thumbnail (7×7, all Supabase keeps)")
                if v.get("reproduced_png"):
                    st.image(img(v["reproduced_png"]), caption="re-generated from the manifest")
            with c2:
                checks = [("Manifest well-formed", v["schema_ok"]), ("Signature valid", v["signature_valid"]),
                          ("Signed by this service's key", v["signed_by_this_service"]),
                          ("Names the checkpoint this service runs", v["checkpoint_matches_served"])]
                if v.get("reproduced") is not None:
                    checks.append(("Re-generation reproduces the pixel hash", v["reproduced"]))
                for name, ok in checks:
                    st.markdown(("✅ " if ok else "❌ ") + name)
                for err in v["schema_errors"]:
                    st.error(err)
            st.json(a["manifest"])

# --- Provenance & Model Card ------------------------------------------------
with tabs[6], tab_guard():
    st.header("Provenance")
    pk = api("GET", "/provenance/public_key").json()
    st.markdown(f"Signing key: **Ed25519**, key id `{pk['key_id']}`" + ("" if pk["persistent"] else
                " — ⚠️ ephemeral (set GENSTUDIO_SIGNING_KEY on Render), so manifests will not verify after a restart"))
    st.code(pk["public_key"], language=None)
    st.markdown("""
**What a valid manifest proves**
- This service, holding this key, issued this claim, and nobody has altered a single byte of it since.
- The claim is bound to one exact image: the sha256 of its pixels. Any change to the pixels breaks the binding.
- It names the checkpoint (by hash) and the seed, batch and step count, so this service can re-run the sampler
  and get the same image back — the audit tab does exactly that.

**What it does not prove**
- That an image you found elsewhere is *not* AI-generated: strip or lose the manifest and nothing remains.
  Re-encode, crop or resize the image and the hash no longer matches.
- That the signer is honest: a key proves who signed, not that what they signed is true.
- Anything about the training data beyond what the model card states.
""")
    st.subheader("Verify a manifest you hold")
    pasted = st.text_area("Paste a manifest (JSON)", height=150)
    phash = st.text_input("Optional: sha256 of the pixels you have")
    if st.button("Verify") and pasted.strip():
        try:
            body = {"manifest": json.loads(pasted)} | ({"pixel_sha256": phash.strip()} if phash.strip() else {})
        except json.JSONDecodeError as exc:
            st.error(f"Not valid JSON: {exc}")
        else:
            st.json(api("POST", "/provenance/verify", json=body).json())
    st.header("Model card")
    card = ROOT / "MODEL_CARD.md"
    st.markdown(card.read_text(encoding="utf-8") if card.exists() else "See MODEL_CARD.md in the repository.")
    with st.expander("Service version"):
        st.json(api("GET", "/version").json())
