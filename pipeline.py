"""End-to-end path: inputs -> per-modality analysis -> cross-modal checks -> fusion -> verdict."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from . import backbones as bb
from .analyzers.audio import analyze_audio
from .analyzers.crossmodal import date_consistency, kind_consistency
from .analyzers.image_forensics import _logistic, analyze_image_pixels
from .analyzers.metadata import analyze_metadata
from .analyzers.text import analyze_text, clean_text
from .analyzers.video import analyze_av_sync, analyze_frames, analyze_region_flicker
from .config import load_config
from .errors import InputTooLargeError, VeriFuseError
from .explain import decide
from .fusion import Fusion
from .media_io import identify, load_audio, load_image, sample_frames
from .types import Signal, Verdict

log = logging.getLogger("verifuse")
AUDIO_SR = 32000  # high enough to see vocoder band-limits above 8 kHz


class Analyzer:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.fusion = Fusion(self.cfg)
        self.full = self.cfg["tier"] == "full"

    # ---------- full-tier helpers (never fatal) ----------
    def _try(self, fn, warnings: list[str], what: str):
        try:
            return fn()
        except bb.BackboneUnavailable as e:
            warnings.append(f"{what} skipped: {e}")
        except Exception as e:  # model/runtime problems must not kill the verdict
            log.exception("%s failed", what)
            warnings.append(f"{what} failed: {type(e).__name__}")
        return None

    def _clip_probe(self, images: list[np.ndarray], modality: str) -> Signal:
        probe = bb.load_probe(self.cfg["backbones"]["probes_dir"], "image_probe")
        emb = bb.clip_image_embeddings(images, self.cfg["backbones"]["image"])
        p = float(probe.predict_proba(emb)[:, 1].mean())
        name = "clip_fake_probe" if modality == "image" else "frame_clip_fake_probe"
        return Signal(name, modality, p, 0.85, "manipulation",
                      "A CLIP-based detector trained on real vs AI-generated images rates this as likely synthetic."
                      if p >= 0.5 else "A CLIP-based detector trained on real vs AI-generated images rates this as likely real.",
                      {"p_fake": round(p, 3)})

    def _clip_caption(self, images: list[np.ndarray], caption: str) -> Signal:
        name = self.cfg["backbones"]["crossmodal"]
        sim = float((bb.clip_image_embeddings(images, name) @ bb.clip_text_embedding(caption, name)).max())
        score = _logistic(-sim, center=-0.22, scale=0.03)
        return Signal("clip_caption_mismatch", "cross-modal", score, 0.6, "context",
                      "What the caption describes does not match what the media shows."
                      if score >= 0.5 else "The caption's description is consistent with the visual content.",
                      {"clip_similarity": round(sim, 3)})

    def _wav2vec(self, y: np.ndarray, sr: int) -> Signal:
        from scipy.signal import resample_poly
        y16 = resample_poly(y, 16000, sr).astype(np.float32)
        probe = bb.load_probe(self.cfg["backbones"]["probes_dir"], "audio_probe")
        p = float(probe.predict_proba(bb.wav2vec_embedding(y16, 16000, self.cfg["backbones"]["audio"])[None])[0, 1])
        return Signal("wav2vec_spoof_probe", "audio", p, 0.8, "manipulation",
                      "A wav2vec 2.0 spoof detector rates this voice as likely synthetic or cloned."
                      if p >= 0.5 else "A wav2vec 2.0 spoof detector rates this voice as likely genuine.",
                      {"p_spoof": round(p, 3)})

    def _nli(self, claim: str, evidence: str) -> Signal:
        r = bb.nli_contradiction(evidence, claim, self.cfg["backbones"]["text_nli"])
        c, e = r.get("contradiction", 0), r.get("entailment", 0)
        score = 0.5 + 0.5 * (c - e)
        return Signal("nli_contradiction", "text", score, 0.75, "context",
                      "The claim contradicts the reference evidence provided." if score >= 0.5
                      else "The claim is consistent with the reference evidence provided.",
                      {k: round(v, 3) for k, v in r.items()})

    # ---------- main entry ----------
    def extract_signals(self, files: list[str | Path] | None = None, text: str | None = None,
                        evidence: str | None = None) -> tuple[list[Signal], list[str], list[str]]:
        cfg, files = self.cfg, files or []
        signals: list[Signal] = []
        warnings: list[str] = []
        kinds: set[str] = set()
        visuals: list[np.ndarray] = []
        capture = None
        if text and len(text) > cfg["limits"]["max_text_chars"]:
            raise InputTooLargeError(f"Text is {len(text)} characters; the limit is {cfg['limits']['max_text_chars']}.")
        if not files and not (text and text.strip()):
            raise VeriFuseError("Nothing to analyse: provide at least one file or some text.")

        for f in files:
            item = identify(f, cfg["limits"]["max_file_mb"])
            kinds.add(item.kind)
            if item.kind == "image":
                pil, rgb = load_image(item.path, cfg["image"]["max_side"])
                visuals.append(rgb)
                signals += analyze_image_pixels(rgb, cfg)
                meta, facts = analyze_metadata(item.path, pil)
                signals += meta
                capture = capture or facts.get("capture_date")
                if self.full:
                    s = self._try(lambda: self._clip_probe([rgb], "image"), warnings, "CLIP image probe")
                    signals += [s] if s else []
            elif item.kind == "video":
                frames, _ = sample_frames(item.path, cfg["video"]["frames_to_sample"], cfg["limits"]["max_video_seconds"])
                visuals += frames[:: max(1, len(frames) // 4)]
                vsig = analyze_frames(frames, cfg)
                face_t = next(s for s in vsig if s.name == "temporal_inconsistency")
                if face_t.reliability < 0.3:  # no usable faces -> fall back to whole-frame temporal check
                    dense = analyze_region_flicker(item.path)
                    if dense:
                        vsig = [s for s in vsig if s is not face_t] + [dense]
                signals += vsig
                meta, _ = analyze_metadata(item.path, None)
                signals += [m for m in meta if m.name in ("generator_tag", "editor_tag", "c2pa_present")]
                av = analyze_av_sync(item.path, cfg)
                if av:
                    signals.append(av)
                y = load_audio(item.path, AUDIO_SR, cfg["audio"]["max_seconds"])
                if y is not None and np.abs(y).max() > 1e-3:
                    kinds.add("audio")
                    signals += analyze_audio(y, AUDIO_SR, modality="audio")
                    if self.full:
                        s = self._try(lambda: self._wav2vec(y, AUDIO_SR), warnings, "wav2vec audio probe")
                        signals += [s] if s else []
                else:
                    warnings.append(f"{item.path.name}: no audio track, so voice and lip-sync checks were skipped.")
                if self.full:
                    s = self._try(lambda: self._clip_probe(frames[::4], "video"), warnings, "CLIP frame probe")
                    signals += [s] if s else []
            elif item.kind == "audio":
                y = load_audio(item.path, AUDIO_SR, cfg["audio"]["max_seconds"])
                if y is None:
                    warnings.append(f"{item.path.name}: no decodable audio.")
                    continue
                signals += analyze_audio(y, AUDIO_SR)
                if self.full:
                    s = self._try(lambda: self._wav2vec(y, AUDIO_SR), warnings, "wav2vec audio probe")
                    signals += [s] if s else []

        if text and text.strip():
            kinds.add("text")
            signals += analyze_text(text, cfg)
            caption = clean_text(text)
            for s in (date_consistency(caption, capture), kind_consistency(caption, kinds - {"text"} or {"text"})):
                if s and files:
                    signals.append(s)
            if self.full and visuals:
                s = self._try(lambda: self._clip_caption(visuals, caption), warnings, "CLIP caption check")
                signals += [s] if s else []
            if self.full and evidence and evidence.strip():
                s = self._try(lambda: self._nli(caption, clean_text(evidence)), warnings, "NLI fact check")
                signals += [s] if s else []
        return signals, sorted(kinds), warnings

    def analyze(self, files=None, text=None, evidence=None, drop_modalities: set[str] | None = None) -> Verdict:
        signals, kinds, warnings = self.extract_signals(files, text, evidence)
        if drop_modalities:
            signals = [s for s in signals if s.modality not in drop_modalities]
        p_man, p_mis, contribs = self.fusion.predict(signals)
        if self.fusion.mode == "prior":
            warnings.append("Using prior fusion weights (no trained fusion model found).")
        elif "synthetic" in str(self.fusion.trained_on).lower():
            warnings.append("Fusion weights were fitted on the synthetic smoke-test set; retrain on a real benchmark before relying on scores.")
        return decide(p_man, p_mis, contribs, self.cfg, kinds, warnings, signals)


def analyze(files=None, text=None, evidence=None, config_path=None, **overrides) -> Verdict:
    return Analyzer(load_config(config_path, **overrides)).analyze(files, text, evidence)
