"""Compare sampled-frame visual metrics between baseline and current MP4 videos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np

from genesis_llm.metrics import image_metrics_from_array

VIDEO_KEYS = [
    "01_causal_4d_timelapse.mp4",
    "02_pareidolia_bezier_film.mp4",
    "03_string_art_loom.mp4",
    "04a_morphogenesis_growth.mp4",
    "04b_falling_sand_symphony.mp4",
    "04c_fourier_eclipse_pulse.mp4",
    "06_cat_eating.mp4",
]
FIELDS = ["sharpness", "rms_contrast", "colorfulness", "entropy", "edge_density"]


def sample_video_metrics(path: Path, max_frames: int = 12) -> dict[str, float]:
    frames: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        return {}
    idx = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).astype(int)
    per_frame = [image_metrics_from_array(frames[i]) for i in idx]
    agg = {f: round(float(np.mean([m[f] for m in per_frame])), 3) for f in FIELDS}
    agg["frames"] = float(len(frames))
    agg["width"] = float(frames[0].shape[1])
    agg["height"] = float(frames[0].shape[0])
    return agg


def main() -> None:
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs_baseline")
    new_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs")
    report: dict[str, dict] = {"baseline": {}, "current": {}, "deltas_pct": {}}
    print(f"{'video':36s} {'metric':13s} {'before':>10s} {'after':>10s} {'delta':>9s}")
    for name in VIDEO_KEYS:
        bp, np_ = base_dir / name, new_dir / name
        if not bp.exists() or not np_.exists():
            continue
        b = sample_video_metrics(bp)
        n = sample_video_metrics(np_)
        report["baseline"][name] = b
        report["current"][name] = n
        report["deltas_pct"][name] = {}
        for f in FIELDS:
            pct = (n[f] - b[f]) / (abs(b[f]) + 1e-9) * 100.0
            report["deltas_pct"][name][f] = round(pct, 1)
            print(f"{name:36s} {f:13s} {b[f]:10.3f} {n[f]:10.3f} {pct:+8.1f}%")
        print("-" * 84)
    (new_dir / "video_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
