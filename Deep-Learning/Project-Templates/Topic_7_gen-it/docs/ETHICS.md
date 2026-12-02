# Ethics: harms, provenance, watermarking, governance, stewardship

GenStudio only draws bars and squares. The harms below do not come from these
pictures. They come from the *service pattern*: an API that turns a seed into an
image nobody photographed. Swap the checkpoint for one trained on faces or news
photos and every line of `api/main.py` still works. So this section is written for
that version, and judges GenStudio's mitigations by whether they would still hold
there.

## 1. A named, realistic harm: fabricated photographic evidence

**The harm.** Synthetic images presented as real photographs: a "photo" of an
explosion near a government building, of a candidate somewhere they never were, or a
fabricated intimate image of a real person. The first spreads before anyone checks.
The second outlives every correction. The third harms someone who never agreed to be
in any dataset. In each case the damage comes from the viewer's belief that a camera
recorded it. And once fakes are common, a real photograph can be dismissed as "AI"
too.

**Who is harmed.** People depicted without consent, people who act on false
information, and the public's ability to trust any image at all.

## 2. Technical mitigations, with their limits made explicit

### 2.1 Content provenance (built): C2PA-style signed manifests
Every image GenStudio emits gets a manifest (`shared/provenance.py`). The manifest
declares `c2pa.created` with the IPTC source type `trainedAlgorithmicMedia`, binds to
the sha256 of the exact pixels, names the checkpoint by hash, records the seed and
sampler settings, and is signed with the service's Ed25519 key. Manifests are stored by
`sample_id`. The Sample Audit tab verifies the signature, checks that the signer is this
service, and re-runs the sampler to show that the claim reproduces.

**What it achieves.** An image that arrives *with* its manifest can be traced, without
trusting the person who forwarded it, to this service, this model, and this moment. A
journalist or platform can check it automatically.

**Its limits:**
- **Provenance is opt-in for the bad actor.** Strip the manifest (or never pass it
  on) and nothing is left. Absence of a manifest proves nothing; most real photos have
  none either.
- **The binding is brittle by design.** A screenshot, a crop, a re-encode or a
  one-pixel edit changes the hash. Then the manifest no longer describes the image. It
  does not "partly" match.
- **It proves who signed, not who is honest.** A malicious service can sign false
  claims with its own key. Trust comes from knowing whose keys to trust (in real C2PA,
  certificate chains and trust lists). GenStudio checks only "signed by *this*
  service".
- **The key is a single point of failure.** If `GENSTUDIO_SIGNING_KEY` leaks, anyone
  can mint "genuine" GenStudio manifests until it is rotated.

### 2.2 Invisible watermarking (described, not built)
A watermark hides a signal in the pixels themselves (spread-spectrum patterns,
frequency-domain marks, or learned marks such as Google's SynthID), so the "this is
synthetic" claim survives when metadata is stripped and can survive mild re-encoding.

**Its limits:** a known watermark can be removed. Regeneration attacks (add noise, then
denoise with another diffusion model) wash out most marks while keeping the image.
Detectors have false positives, and wrongly labelling a real photo as fake is a harm of
its own. A 28×28 grayscale image also has too little capacity to hide a robust mark,
which is one reason GenStudio does not pretend to watermark. Provenance and
watermarking are complements: the manifest is precise but fragile, and the watermark is
robust but vague.

### 2.3 Data minimisation (built)
GenStudio stores no generated pixels: only a hash and a 49-byte thumbnail. So a breach
of the database cannot leak a gallery of generated images, and the audit trail still
works. For a face-generating service, this is also what stops the log from becoming a
library of the very images that cause harm.

## 3. Governance-level mitigations

Technology narrows misuse. Governance decides what the service is *for*:

1. **An acceptable-use policy that forbids depicting real, identifiable people** without
   documented consent, and forbids presenting outputs as photographs. It should be
   enforced by access control (API keys tied to accounts), not just written in a terms
   page.
2. **Rate limits and per-account audit logs.** The hash log already makes "did this
   service generate this exact image, and when?" answerable. Tying samples to accounts
   would make "who asked for it?" answerable too, with a retention period short enough
   to respect user privacy.
3. **Disclosure duties downstream.** Require integrators to show a visible "AI-generated"
   label wherever outputs are displayed. This is the direction of Article 50 of the EU AI
   Act (machine-readable marking of synthetic content and disclosure of deepfakes).
4. **Key management as policy.** Rotate signing keys on a schedule and on any suspected
   leak, publish the current and revoked public keys, and never let the key reach the UI
   tier (it lives only in Render's secret store).
5. **An incident path.** A way for anyone depicted in a generated image to report it.
   The pixel-hash index (`gs_samples_pixel_sha256`) can then confirm or rule out that
   this service produced it, without storing the image to begin with.
6. **Honest model documentation.** The model card states what the models can and cannot
   produce, and what the provenance does and does not prove, so integrators do not
   overclaim on GenStudio's behalf.

## 4. Christian-worldview reflection: stewardship of a generative model

> "The LORD God took the man, and put him into the garden of Eden to dress it and to
> keep it." (Genesis 2:15)

The first job given to people was double: to *cultivate*, which means making something
new out of what was given, and to *keep*, which means guarding it. A generative model
is pure cultivation. From noise and a seed it makes something that was not there
before. I think that creativity is good, and that it reflects a Creator who made us
able to make. But the same verse puts guarding right next to making, and with
generative models it is the guarding that gets left behind.

What generative models put at risk is truthful witness. "Thou shalt not bear false
witness against thy neighbour" (Exodus 20:16) was given about testimony, and a
photograph is the most persuasive testimony our culture has. A model that can produce a
convincing photograph of a neighbour doing something they never did is a machine for
false witness, whatever its builder intended. Building one carries a duty that
building a calculator does not: to make sure the system *tells the truth about what it
made*. That is why every GenStudio image declares itself as `trainedAlgorithmicMedia`
and is signed. The point is not to look compliant. Each image should carry its own
honest testimony about where it came from.

Stewardship also means not claiming more than is true about my own safeguards. It
would be easy to say "every image is watermarked and traceable". That would itself be
a small false witness. The manifest can be stripped and the binding breaks on a
screenshot, and I have written both limits into the README, the model card and the
audit tab, next to the claims they qualify. "Let him that stole steal no more"
(Ephesians 4:28) is followed by a call to *work with one's hands the thing which is
good*. For a builder, I read that as restraint plus construction. Refuse the uses that
harm the neighbour, and put real effort into the safeguards, even the unglamorous ones
like key rotation and data minimisation, that nobody notices until they are missing.

In the end the model is entrusted to me the way the garden was entrusted to Adam. I did
not create the mathematics, the datasets the field learned from, or the people who will
see its outputs. I am answerable for what I let it do to them.
