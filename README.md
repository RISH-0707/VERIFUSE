# VeriFuse: explainable multimodal misinformation & deepfake detection

**Team:** [Team Name] · **Hackathon:** DOOMSNIGHT ML Sprint 2026 (GDG On Campus NSEC), Problem 04 "Multimodal Misinformation & Deepfake Detection System"

VeriFuse takes an image, video or audio clip, plus the caption it was shared with. It returns one of four verdicts: **AUTHENTIC**, **MANIPULATED** (the media itself was edited or synthesised), **MISINFORMATION** (the media may be real, but the claim or context is misleading) or **INCONCLUSIVE**. Each verdict comes with a confidence score and a plain-language list of the signals behind it.

![web UI](docs/web_ui.png)

---

## 1. The problem

Generative tools now make convincing fake faces, cloned voices and photoreal images in seconds. The damage falls on:

- **voters**, who see fabricated candidate clips before elections;
- **newsrooms**, which must verify user footage under deadline pressure;
- **finance teams and families**, who are targeted by cloned-voice "CEO" or "relative in trouble" calls;
- **individuals**, whose faces are swapped into reputational or intimate fakes.

**Why one modality is not enough.** A lot of harmful content is *mixed*:

| Pattern | What a single-modality detector sees | What gives it away |
|---|---|---|
| Real photo, false caption ("flood **today**") | a genuine photo → "authentic" | caption date vs capture date; caption vs scene |
| Real footage, cloned voice dubbed over it | genuine video frames | audio spoof cues + **lip motion vs speech mismatch** |
| Face-swap video | plausible single frames | **temporal flicker** across frames, blend boundary |
| AI image with a sober, sourced-sounding caption | a calm caption → "fine" | generator artefacts in the spectrum, generator tags |

VeriFuse scores **visual artefacts, temporal consistency, audio-visual sync, audio spoof cues, metadata and textual claims together**. It then checks whether those signals agree with each other.

---

## 2. Quick start (lite tier, about 3 minutes, no downloads, CPU only)

```bash
git clone [repo-url] verifuse && cd verifuse
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # also install ffmpeg: apt/brew/choco install ffmpeg
python -m pytest -q                                      # 15 tests, all green
PYTHONPATH=src python -m verifuse analyze samples/04_recycled_photo_false_caption.jpg \
  --text "BREAKING: city underwater TODAY!!! They don't want you to see this. Share before deleted!"
python app/web.py                                        # web UI at http://127.0.0.1:7860
```

`make demo` runs every shipped sample (about 3 s). `make eval` reproduces the reported synthetic results.

### Full tier (pretrained backbones)

```bash
pip install -r requirements-full.txt
python scripts/train_probes.py image --manifest data/<real-vs-generated>_train.csv   # see section 4
python scripts/train_probes.py audio --manifest data/asvspoof_train.csv
PYTHONPATH=src python -m verifuse analyze clip.mp4 --text "..." --evidence "trusted report text" --tier full
```

The backbones download from the Hugging Face Hub on first use (about 2 GB in total). The probe heads are small `.joblib` files written to `models/probes/`. If a backbone or probe is missing, that signal is skipped with a visible note. The verdict is still produced from the remaining signals.

---

## 3. How it works

```
 inputs            per-modality analysis                      fusion                    output
 ───────           ─────────────────────                      ──────                    ──────
 image ──► ELA · noise residual · FFT spectrum · [CLIP probe] ─┐
          └► EXIF / generator tags / C2PA marker ──────────────┤
 video ──► frame sampling → face crop → per-frame forensics ───┤   each signal =          verdict
          ├► temporal flicker (faces) / region flicker (frames)┼─► (score − 0.5)×reliability ─► + confidence
          └► lip-motion ↔ speech-energy sync ──────────────────┤   → multinomial logistic   + top reasons
 audio ──► band-limit · prosody · [wav2vec 2.0 probe] ─────────┤     regression (stacking)  + per-signal table
 text  ──► cleaning → claim-framing cues · [DeBERTa NLI vs evidence]                        + ELA heatmap
 cross ──► caption year ↔ capture date · caption kind ↔ media · [CLIP caption↔image] ─┘
```

`[bracketed]` = full tier only.

### Model choices (AI/ML approach)

| Modality | Backbone | Why this one |
|---|---|---|
| Image / frames | **CLIP ViT-L/14 + linear probe** (UnivFD recipe) | Ojha et al. (CVPR 2023) show that a linear probe on frozen CLIP features generalises to unseen generators much better than end-to-end CNNs, and it trains on CPU. |
| Image (lite) | ELA, sensor-noise residual, FFT high-band peaks | Training-free, well-documented forensics that explain themselves visually (heatmap); the spectral check targets the up-sampling artefacts of GAN/diffusion decoders (Durall et al., 2020). |
| Video | Haar face crops + temporal flicker; phase-correlated region flicker | Face-swaps are generated frame by frame, so instability *over time* is the robust cue. The face-independent fallback catches frame-wise compositing. |
| Audio-visual | Mouth-region motion vs speech RMS envelope (±3-frame lag) | A lip-sync or dub breaks this correlation even when each stream looks clean on its own. |
| Audio | **wav2vec 2.0 base + linear probe** | Self-supervised speech features underpin the strongest ASVspoof systems (Tak et al., 2022). The lite heuristics (vocoder band-limit, prosody regularity) are a weak but explainable fallback. |
| Text | **DeBERTa-v3 NLI** (MNLI + FEVER + ANLI) | Strong zero-shot contradiction detection against supplied evidence. Lite scores claim *framing* (urgency, suppression claims, unsourced stats). It never claims to know truth on its own. |
| Cross-modal | **CLIP ViT-B/32 similarity**; date/kind checks | Standard baseline for out-of-context detection (NewsCLIPpings, Luo et al. 2021); the date check catches recycled media with zero models. |

### Fusion strategy: late fusion with a learned meta-classifier (stacking)

Each signal becomes one feature, `x = (score − 0.5) × reliability`, set to 0 when the signal is absent. A **multinomial logistic regression** over these features predicts the three classes. We chose this because:

1. **Missing modalities are normal.** A silent video or a photo without a caption simply contributes zeros. Early fusion would need every input to be present.
2. **The backbones stay frozen and swappable.** Only this tiny model is retrained per dataset, in seconds.
3. **The explanations are exact.** Coefficient × feature is the additive contribution shown in the UI, not a post-hoc approximation.
4. **It is hard to overfit** on hackathon-sized labelled sets (L2-regularised, class-balanced).

If no trained model exists, transparent prior weights from `config/default.yaml` are used, and the UI says so. The decision rule is: MANIPULATED if P(manipulated) ≥ 0.5, else MISINFORMATION if P(misinfo) ≥ 0.5, else AUTHENTIC. Any score within 0.10 of a threshold is flagged **low confidence → human review**.

---

## 4. Data and preprocessing

### Datasets (for real training and evaluation)

| Purpose | Dataset | Access |
|---|---|---|
| Face-swap / re-enactment video | FaceForensics++ (c23), Celeb-DF v2, DFDC preview | Request forms; research licence |
| AI-generated images | GenImage, CIFAKE, ForenSynths (CNNDetection) | Public |
| Synthetic / cloned speech | ASVspoof 2019 LA (+ 2021 DF for robustness) | Public, registration |
| Out-of-context image–caption | NewsCLIPpings | Public (built on VisualNews) |
| Text claims | LIAR, FEVER (for NLI evidence pairs) | Public |
| [Your own collected set] | [describe source, licence, size] | [ ] |

Convert any of these to a manifest with `scripts/build_manifest.py` (folder per label, optional `captions.csv`). The split is **grouped by source ID** (prefix before `__`), so frames or clips from one source video never appear in both train and test.

### Preprocessing pipeline

- **Images:** decoded by content (magic bytes, not extension), EXIF preserved for the metadata checks, longest side resized to 1024, RGB uint8. ELA uses a JPEG re-save at q = 90 and 32-px block statistics. The noise residual is the image minus its 3×3 median, with local standard deviation per block. The spectrum is a log-magnitude 2-D FFT of the high band.
- **Video:** 16 uniformly sampled frames (max 120 s), Haar frontal-face detection (largest face, 25 % margin), with per-frame forensics on the face crops. Dense consecutive frames (2–4 s) feed the flicker and lip-sync checks. Global motion is removed with phase correlation before frame differencing.
- **Audio:** ffmpeg → mono, 32 kHz for the heuristics (to see vocoder cut-offs above 8 kHz) and 16 kHz for wav2vec 2.0, capped at 30 s.
- **Text:** Unicode NFKC, HTML unescape, URL and @handle removal, control-character stripping, whitespace collapse.
- **Augmentation (probe training):** JPEG re-compression q ∈ [60, 95], random resize 0.5–1.0, Gaussian blur σ ≤ 1, which mimics social-media laundering. For audio: codec re-encoding (MP3/Opus) and additive noise at 10–30 dB SNR. [Mark which you actually used.]

---

## 5. Evaluation

### What is in this repo right now

`results/synthetic/` holds a **synthetic smoke test**. The 240 items are procedurally generated (camera-like JPEGs with EXIF, splices with a different compression history, "AI-like" up-sampled PNGs, band-limited synthetic voices, frame-composited videos, and recycled photos with false captions). About 30 % are deliberately hard cases. The split is 168 train / 72 held-out test.

> ⚠️ **These numbers only show that the pipeline trains, evaluates and ablates end to end. They are not evidence of real-world accuracy.** Real numbers must come from the benchmarks above.

| Metric (held-out synthetic test, n = 72) | Value |
|---|---|
| Accuracy | 0.903 |
| Macro precision / recall / F1 | 0.914 / 0.907 / 0.910 |
| ROC-AUC (one-vs-rest, macro) | 0.981 |
| ROC-AUC (fake vs real, binary) | 0.961 |

![confusion matrix](results/synthetic/confusion_matrix.png)

**Ablation** (fusion retrained without, or with only, each modality group; macro F1 on the same test set):

| Setting | Macro F1 |
|---|---|
| All modalities | 0.910 |
| without visual | 0.923 |
| without audio | 0.859 |
| without text + context | 0.659 |
| without metadata | 0.922 |
| visual only / audio only / text+context only / metadata only | 0.668 / 0.293 / 0.808 / 0.491 |

What the ablation says, honestly: on this synthetic set the text and cross-modal context group carries the misinformation class, and no single group comes close to the fused system. Removing the visual or metadata group slightly *raises* F1 here. That is a sign that, on 72 test items, those weak lite heuristics add noise. On real data they should be replaced by the CLIP probe and re-tested.

### Real-benchmark results (fill in)

| Benchmark | Split | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|---|
| FaceForensics++ c23 (video) | official test | [ ] | [ ] | [ ] |
| ASVspoof 2019 LA (audio) | eval | [ ] | [ ] | [ ] (also report EER) |
| NewsCLIPpings (image–caption) | merged-balanced test | [ ] | [ ] | [ ] |
| [Your mixed multimodal set] | held-out | [ ] | [ ] | [ ] |

Reproduce on any manifest:

```bash
python scripts/build_manifest.py --root data/<set> --out data/<set>
python scripts/evaluate.py --train data/<set>_train.csv --test data/<set>_test.csv --tag <set> [--tier full]
python scripts/train_fusion.py --train data/<set>_train.csv --tag <set>       # ships the weights to models/fusion.joblib
```

Outputs go to `results/<tag>/`: `metrics.json`, `confusion_matrix.png`, `ablation.csv`, `ablation.png` and `REPORT.md`.

---

## 6. Repository layout

```
config/default.yaml        every threshold, limit and model name (no magic numbers in code)
src/verifuse/
  pipeline.py              entry point: Analyzer.analyze(files, text, evidence) -> Verdict
  media_io.py              type sniffing, size limits, decoding, frame/audio extraction
  analyzers/               image_forensics, metadata, video, audio, text, crossmodal
  backbones/               lazy-loaded CLIP / wav2vec 2.0 / DeBERTa (full tier)
  fusion.py                late-fusion stacker + prior fallback
  explain.py               verdict rule + plain-language explanation
  cli.py                   python -m verifuse analyze ...
app/web.py                 Flask UI (upload -> verdict, bars, reasons, ELA heatmap)
scripts/                   make_synthetic_data, build_manifest, train_probes, train_fusion, evaluate
models/                    fusion.joblib (fitted on SYNTHETIC data, retrain for real use), Haar cascade
samples/                   8 demo inputs + demo_cases.csv (synthetic stand-ins, see below)
results/synthetic/         metrics.json, confusion matrix, ablation (synthetic smoke test)
docs/DEMO.md               8-minute demo script + Q&A prep
docs/VeriFuse_DOOMSNIGHT_Deck.pptx + VeriFuse_DOOMSNIGHT_Slide_Spec.md   pitch deck (official template) and slide spec
tests/                     15 pytest cases incl. corrupt / unsupported input handling
```

**Model weights:** `models/fusion.joblib` is included (2 KB). It was fitted on the synthetic set, and the app warns about this until you retrain it. The full-tier backbones download automatically. The probe heads are produced by `scripts/train_probes.py`. [If you publish trained probes, add the download link and SHA-256 here.]

**Demo samples** are synthetic stand-ins so the repo carries no third-party faces or voices. For the live demo, add real benchmark clips you are licensed to show, e.g. a FaceForensics++ pair. [List them here.]

---

## 7. Limitations

- **The lite tier is heuristic.** ELA and noise checks are fooled by heavy re-compression, resizing and screenshots. Spectral checks are weaker on newer diffusion models. Treat lite verdicts as triage.
- **Text cannot prove falsehood alone.** Without evidence (`--evidence` + full tier), the text signal measures *framing*, not truth. A calm, well-written lie passes.
- **Face checks need visible frontal faces.** Haar misses profiles and small or occluded faces, and the system then falls back to whole-frame checks at lower reliability.
- **Audio heuristics confuse phone-quality genuine speech with band-limited synthetic speech.** The shipped `06_authentic_voice.wav` is deliberately close to the line and is flagged low-confidence.
- **Generalisation.** Detectors trained on today's generators degrade on tomorrow's. Plan periodic probe retraining and report cross-generator results.
- **Evaluation in this repo is synthetic** until the real-benchmark table is filled in.

## 8. Adversarial robustness

Known attacks include re-compression and resizing laundering, adversarial perturbations against the CLIP probe, metadata stripping or forging, and caption paraphrasing. The current mitigations are:

- independent signals that would all need to be defeated at once;
- metadata weighted low, because it is easy to forge;
- augmentation during probe training;
- explicit low-confidence flags.

Not yet done: adversarial training and certified robustness.

## 9. Ethics and responsible use

- **Decision support, not a verdict machine.** Output must not be the sole basis for removing content, accusing a person, or any legal or employment action. The UI says this on every result.
- **Bias.** Face-based detectors have shown accuracy gaps across skin tones and genders (e.g. reported on DFDC). Report per-group metrics where demographic labels exist [ ], and don't deploy face checks where they're unmeasured.
- **Privacy.** Uploads are processed in a temporary directory and deleted after the request. Nothing is logged except errors. Don't upload private intimate imagery of others. Report it to platform or legal channels instead.
- **Dual use.** Explanations could teach someone to evade detection. Expose detailed signal tables to trusted reviewers, and show only the summary to the public.
- **Datasets.** Respect each benchmark's licence (FaceForensics++ and Celeb-DF are research-only).

## 10. References

Ojha, Li & Lee, *Towards Universal Fake Image Detectors*, CVPR 2023 · Rössler et al., *FaceForensics++*, ICCV 2019 · Wang et al., *ASVspoof 2019*, Computer Speech & Language 2020 · Tak et al., *Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation*, Odyssey 2022 · Luo, Darrell & Rohrbach, *NewsCLIPpings*, EMNLP 2021 · Durall, Keuper & Keuper, *Watch your Up-Convolution*, CVPR 2020 · He et al., *DeBERTaV3*, ICLR 2023 · Radford et al., *CLIP*, ICML 2021 · Baevski et al., *wav2vec 2.0*, NeurIPS 2020.
