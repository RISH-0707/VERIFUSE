"""Command line: python -m verifuse analyze <files...> [--text "caption"] [--json]"""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .errors import VeriFuseError
from .pipeline import Analyzer

COLORS = {"AUTHENTIC": "\033[92m", "MANIPULATED": "\033[91m", "MISINFORMATION": "\033[93m", "INCONCLUSIVE": "\033[90m"}
RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"


def bar(p: float, width: int = 20) -> str:
    n = round(p * width)
    return "█" * n + "░" * (width - n)


def render(v, color: bool = True) -> str:
    c = (lambda code: code) if color else (lambda code: "")
    out = [
        "",
        f"{c(BOLD)}{c(COLORS[v.label])}  VERDICT: {v.label}{c(RESET)}   confidence {v.confidence:.0%}"
        + ("  (low confidence)" if v.low_confidence else ""),
        f"  inputs: {', '.join(v.modalities)}",
        "",
        f"  P(manipulated)     {bar(v.p_manipulated)} {v.p_manipulated:.2f}",
        f"  P(misinformation)  {bar(v.p_misinformation)} {v.p_misinformation:.2f}",
        "",
        f"{c(BOLD)}  Why{c(RESET)}",
    ]
    out += ["  " + line for line in v.explanation.splitlines()]
    out += ["", f"{c(BOLD)}  Signals (strongest first){c(RESET)}"]
    for ct in v.contributions[:8]:
        arrow = "▲ fake" if ct.effect > 0 else "▼ real"
        out.append(f"  {ct.modality:<13} {ct.signal:<26} {arrow}  {ct.effect:+.3f}")
    for w in v.warnings:
        out.append(f"{c(DIM)}  note: {w}{c(RESET)}")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verifuse", description="Explainable multimodal misinformation & deepfake detection")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse files and/or a caption")
    a.add_argument("files", nargs="*", help="image / video / audio files")
    a.add_argument("--text", help="caption or claim that accompanies the media")
    a.add_argument("--evidence", help="(full tier) reference text to fact-check the claim against")
    a.add_argument("--config", help="YAML file overriding config/default.yaml")
    a.add_argument("--tier", choices=["lite", "full"])
    a.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, tier=args.tier)
        v = Analyzer(cfg).analyze(args.files, args.text, args.evidence)
    except VeriFuseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        d = v.to_dict()
        for s in d["signals"]:
            s["details"] = {k: val for k, val in s["details"].items() if not hasattr(val, "shape")}
        print(json.dumps(d, indent=2, default=str))
    else:
        print(render(v, color=sys.stdout.isatty()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
