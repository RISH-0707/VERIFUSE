"""Evidence fusion: late fusion with a learned meta-classifier (stacking).

Each analyzer emits a calibrated-ish score in [0,1] plus a reliability. We encode every
known signal as  x = (score - 0.5) * reliability  (0 when the signal is absent), so a
missing modality contributes nothing instead of being imputed. A multinomial logistic
regression over these features predicts AUTHENTIC / MANIPULATED / MISINFORMATION.

Why late fusion + logistic regression:
  * Modalities are often missing (an image with no caption, a silent video); late fusion
    degrades gracefully where early (feature-level) fusion would need every input.
  * Backbones stay frozen and swappable; only this tiny model is retrained per dataset.
  * Coefficients x feature values give an exact, additive explanation of every verdict.
  * It trains in seconds and is hard to overfit on hackathon-sized labelled sets.
If no trained model is present, transparent prior weights from config are used instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import Contribution, Signal

SIGNALS = [
    "ela_inconsistency", "noise_inconsistency", "spectral_artifacts", "clip_fake_probe",
    "generator_tag", "editor_tag", "no_camera_metadata", "camera_metadata", "c2pa_present",
    "frame_ela_inconsistency", "frame_noise_inconsistency", "frame_spectral_artifacts",
    "temporal_inconsistency", "frame_clip_fake_probe",
    "av_sync", "audio_spoof_cues", "wav2vec_spoof_probe",
    "text_claim", "nli_contradiction",
    "date_mismatch", "kind_mismatch", "clip_caption_mismatch",
]
CLASSES = ["AUTHENTIC", "MANIPULATED", "MISINFORMATION"]

PRIOR_KEY = {
    "ela_inconsistency": "image_forensics", "noise_inconsistency": "image_forensics",
    "spectral_artifacts": "image_forensics", "clip_fake_probe": "image_forensics",
    "frame_ela_inconsistency": "image_forensics", "frame_noise_inconsistency": "image_forensics",
    "frame_spectral_artifacts": "image_forensics", "frame_clip_fake_probe": "image_forensics",
    "generator_tag": "metadata", "editor_tag": "metadata", "no_camera_metadata": "metadata",
    "camera_metadata": "metadata", "c2pa_present": "metadata",
    "temporal_inconsistency": "video_temporal", "av_sync": "av_sync",
    "audio_spoof_cues": "audio_spoof", "wav2vec_spoof_probe": "audio_spoof",
    "text_claim": "text_claim", "nli_contradiction": "text_claim",
    "date_mismatch": "crossmodal", "kind_mismatch": "crossmodal", "clip_caption_mismatch": "crossmodal",
}


def featurize(signals: list[Signal]) -> np.ndarray:
    x = np.zeros(len(SIGNALS), dtype=np.float32)
    for s in signals:
        if s.name in SIGNALS:
            x[SIGNALS.index(s.name)] = (s.score - 0.5) * s.reliability
    return x


class Fusion:
    def __init__(self, cfg: dict):
        self.cfg = cfg["fusion"]
        self.model = None
        self.trained_on = None
        p = Path(self.cfg["model_path"])
        if p.exists():
            import joblib
            bundle = joblib.load(p)
            if bundle.get("signals") == SIGNALS:
                self.model = bundle["model"]
                self.trained_on = bundle.get("trained_on", "unknown data")

    @property
    def mode(self) -> str:
        return "learned" if self.model is not None else "prior"

    def predict(self, signals: list[Signal]) -> tuple[float, float, list[Contribution]]:
        """Return (p_manipulated, p_misinformation, contributions)."""
        by_name = {s.name: s for s in signals}
        x = featurize(signals)
        if self.model is not None:
            proba = self.model.predict_proba(x[None])[0]
            classes = list(self.model.classes_)
            p_man = float(proba[classes.index("MANIPULATED")])
            p_mis = float(proba[classes.index("MISINFORMATION")])
            coef = self.model.coef_
            c_man, c_mis, c_auth = (coef[classes.index(c)] for c in ("MANIPULATED", "MISINFORMATION", "AUTHENTIC"))
            effects = {n: float(x[i] * (max(c_man[i], c_mis[i]) - c_auth[i])) for i, n in enumerate(SIGNALS) if n in by_name}
        else:
            w = self.cfg["prior_weights"]
            groups: dict[str, list[tuple[float, float]]] = {"manipulation": [], "context": []}
            effects = {}
            for s in signals:
                wt = w.get(PRIOR_KEY.get(s.name, ""), 0.5) * s.reliability
                groups[s.group].append(((s.score - 0.5), wt))
                effects[s.name] = (s.score - 0.5) * wt

            def agg(items):
                if not items:
                    return 0.0
                # strongest evidence dominates; the mean keeps one weak cue from deciding alone
                eff = [d * w_ for d, w_ in items]
                return 0.6 * max(eff, key=abs) + 0.4 * float(np.sum(eff) / (np.sum([w_ for _, w_ in items]) + 1e-6)) * 0.5
            p_man = float(1 / (1 + np.exp(-9 * agg(groups["manipulation"]))))
            p_mis = float(1 / (1 + np.exp(-9 * agg(groups["context"]))))
        contribs = [Contribution(n, by_name[n].modality, by_name[n].group, round(e, 4), by_name[n].evidence)
                    for n, e in sorted(effects.items(), key=lambda kv: -abs(kv[1]))]
        return p_man, p_mis, contribs


def train_fusion(X: np.ndarray, y: list[str], out_path: str, C: float = 1.0, trained_on: str = "unspecified"):
    import joblib
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    model.fit(X, y)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "signals": SIGNALS, "trained_on": trained_on}, out_path)
    return model
