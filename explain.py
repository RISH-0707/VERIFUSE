"""Turn fused scores into a verdict and a plain-language explanation."""
from __future__ import annotations

from .types import Contribution, Verdict

LABEL_TEXT = {
    "AUTHENTIC": "No strong signs of manipulation or misleading context were found.",
    "MANIPULATED": "The media itself shows signs of being edited or synthetically generated.",
    "MISINFORMATION": "The media may be genuine, but the claim or context attached to it looks misleading.",
    "INCONCLUSIVE": "There was not enough reliable evidence to reach a verdict.",
}


def decide(p_man: float, p_mis: float, contribs: list[Contribution], cfg: dict,
           modalities: list[str], warnings: list[str], signals) -> Verdict:
    th = cfg["fusion"]["thresholds"]
    band = th["uncertain_band"]
    reliable = [s for s in signals if s.reliability >= 0.3]
    if not reliable:
        label, conf, near = "INCONCLUSIVE", 0.0, True
    elif p_man >= th["manipulated"]:
        label, conf, near = "MANIPULATED", p_man, p_man - th["manipulated"] < band
    elif p_mis >= th["misinformation"]:
        label, conf, near = "MISINFORMATION", p_mis, p_mis - th["misinformation"] < band
    else:
        top = max(p_man, p_mis)
        label, conf = "AUTHENTIC", 1 - top
        near = min(th["manipulated"] - p_man, th["misinformation"] - p_mis) < band

    group = {"MANIPULATED": "manipulation", "MISINFORMATION": "context"}.get(label)
    toward = [c for c in contribs if c.effect > 0 and (group is None or c.group == group)]
    against = [c for c in contribs if c.effect < 0]
    lines = [LABEL_TEXT[label]]
    if label in ("MANIPULATED", "MISINFORMATION") and toward:
        lines.append("Main reasons:")
        lines += [f"  - {c.evidence}" for c in toward[:3]]
        if against:
            lines.append(f"Pointing the other way: {against[0].evidence}")
    elif label == "AUTHENTIC":
        if against:
            lines.append("Supporting checks:")
            lines += [f"  - {c.evidence}" for c in against[:3]]
        weak = [c for c in contribs if c.effect > 0]
        if weak:
            lines.append(f"Weak flag worth a human look: {weak[0].evidence}")
    if near:
        lines.append("Low confidence: the result sits close to the decision threshold, so treat it as a lead for human review, not a final answer.")
    lines.append("This is an automated assessment to support human judgement, not proof.")
    return Verdict(label, float(conf), p_man, p_mis, near, contribs, "\n".join(lines), modalities, warnings, list(signals))
