"""Shared data types. Every analyzer returns Signals; fusion turns Signals into a Verdict."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Group = Literal["manipulation", "context"]
Label = Literal["AUTHENTIC", "MANIPULATED", "MISINFORMATION", "INCONCLUSIVE"]


@dataclass
class Signal:
    """One piece of evidence.

    score:      0.0 = looks authentic, 1.0 = looks fake / inconsistent.
    reliability:how much this analyzer trusts its own reading (0..1), e.g. low when
                a face was too small or an audio clip too short.
    group:      'manipulation' = the media itself was altered or synthesised;
                'context'      = media may be real but the claim / pairing is misleading.
    """
    name: str
    modality: str
    score: float
    reliability: float
    group: Group
    evidence: str
    details: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.score = float(min(max(self.score, 0.0), 1.0))
        self.reliability = float(min(max(self.reliability, 0.0), 1.0))


@dataclass
class Contribution:
    signal: str
    modality: str
    group: Group
    effect: float          # signed push toward "fake" (+) or "authentic" (-)
    evidence: str


@dataclass
class Verdict:
    label: Label
    confidence: float                  # 0..1, confidence in `label`
    p_manipulated: float
    p_misinformation: float
    low_confidence: bool
    contributions: list[Contribution]
    explanation: str
    modalities: list[str]
    warnings: list[str] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = round(self.confidence, 3)
        d["p_manipulated"] = round(self.p_manipulated, 3)
        d["p_misinformation"] = round(self.p_misinformation, 3)
        return d
