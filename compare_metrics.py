"""Compare image metrics between a baseline folder and the current outputs folder.

Usage:
    python compare_metrics.py [baseline_dir] [current_dir]
Writes metrics_comparison.json + comparison_report.md into the current dir.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from genesis_llm.metrics import image_metrics, landscape_horizon_band_score

PNG_KEYS = [
    "01_causal_4d_final.png",
    "01_causal_4d_timeline.png",
    "02_pareidolia_torii_final.png",
    "02_pareidolia_evolution.png",
    "03_radon_tomography_panel.png",
    "03_string_art_owl.png",
    "04a_morphogenesis_coral.png",
    "04b_falling_sand_desert.png",
    "04c_fourier_eclipse.png",
    "04c_fourier_progression.png",
    "05_logit_quadtree_painting.png",
    "05_logit_quadtree_analysis.png",
    "06_cat_keyposes.png",
]

FIELDS = ["sharpness", "rms_contrast", "colorfulness", "entropy", "edge_density", "horizon_band"]
LOWER_IS_BETTER = {"horizon_band"}


def _metrics_with_band(path: Path) -> dict[str, float]:
    m = image_metrics(path)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    m["horizon_band"] = landscape_horizon_band_score(rgb)
    return m


def collect(folder: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name in PNG_KEYS:
        p = folder / name
        if p.exists():
            out[name] = _metrics_with_band(p)
    return out


def _fmt_delta(field: str, b: float, n: float) -> str:
    if abs(b) < 1e-9:
        return "n/a" if abs(n) > 1e-9 else "0.0%"
    pct = (n - b) / abs(b) * 100.0
    good = (pct > 0) if field not in LOWER_IS_BETTER else (pct < 0)
    tag = "▲" if good else ("▼" if abs(pct) > 1.0 else "•")
    return f"{pct:+6.1f}% {tag}"


def write_markdown(report: dict, path: Path) -> None:
    lines = [
        "# مقارنة المؤشرات البصرية: قبل / بعد",
        "",
        "| الصورة | المؤشر | قبل | بعد | التغيّر |",
        "|---|---|---:|---:|---:|",
    ]
    for name in PNG_KEYS:
        if name not in report["baseline"] or name not in report["current"]:
            continue
        for f in FIELDS:
            b = report["baseline"][name][f]
            n = report["current"][name][f]
            lines.append(f"| `{name}` | {f} | {b:.3f} | {n:.3f} | {_fmt_delta(f, b, n)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs_baseline")
    new_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs")
    base = collect(base_dir)
    new = collect(new_dir)
    report = {"baseline": base, "current": new, "deltas_pct": {}}
    for name in PNG_KEYS:
        if name not in base or name not in new:
            continue
        deltas = {}
        for f in FIELDS:
            b = base[name][f]
            n = new[name][f]
            deltas[f] = round((n - b) / (abs(b) + 1e-9) * 100.0, 1) if abs(b) > 1e-9 else 0.0
        report["deltas_pct"][name] = deltas

    print(f"{'image':38s} {'metric':13s} {'before':>10s} {'after':>10s} {'delta':>12s}")
    for name in PNG_KEYS:
        if name not in base or name not in new:
            continue
        for f in FIELDS:
            b, n = base[name][f], new[name][f]
            print(f"{name:38s} {f:13s} {b:10.3f} {n:10.3f} {_fmt_delta(f, b, n):>12s}")
        print("-" * 86)
    new_dir.mkdir(parents=True, exist_ok=True)
    (new_dir / "metrics_baseline.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    (new_dir / "metrics_current.json").write_text(json.dumps(new, indent=2), encoding="utf-8")
    (new_dir / "metrics_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, new_dir / "comparison_report.md")


if __name__ == "__main__":
    main()
