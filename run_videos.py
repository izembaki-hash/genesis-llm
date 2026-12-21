"""Run Genesis-LLM Video Studio across all non-pixel animation paradigms."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from genesis_llm.cat_eating import render_cat_eating_video, render_cat_keypose_strip
from genesis_llm.gallery import generate_gallery_html
from genesis_llm.video_studio import (
    render_causal_4d_timelapse_video,
    render_falling_sand_video,
    render_fourier_eclipse_video,
    render_morphogenesis_video,
    render_pareidolia_bezier_video_and_svg,
    render_string_art_loom_video,
)
from run_showcase import build_celestial_fourier_harmonics


def run_all_videos(out_dir: Path, skip_existing: bool = False) -> dict[str, str]:
    """Generate MP4 videos and Animated SVG for all visual engines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    timings: dict[str, float] = {}

    def _skip(path: Path, step: str) -> bool:
        if skip_existing and path.exists() and path.stat().st_size > 0:
            print(f"[{step}] Reusing existing {path}", flush=True)
            return True
        return False

    # 1. 4D Causal time-lapse
    p_4d = out_dir / "01_causal_4d_timelapse.mp4"
    if _skip(p_4d, "1/7"):
        results["video_causal_4d"] = str(p_4d)
    else:
        t0 = time.perf_counter()
        print("[1/7] Rendering 4D Causal 100-Year Time-Lapse MP4...", flush=True)
        v_4d = render_causal_4d_timelapse_video(p_4d)
        results["video_causal_4d"] = str(v_4d)
        timings["video_causal_4d"] = round(time.perf_counter() - t0, 2)
        print(f"      Done in {timings['video_causal_4d']:.2f}s -> {v_4d}", flush=True)

    # 2. Pareidolia film + animated SVG (two outputs, so check both)
    p_par_vid = out_dir / "02_pareidolia_bezier_film.mp4"
    p_par_svg = out_dir / "02_pareidolia_torii_animated.svg"
    if _skip(p_par_vid, "2/7") and _skip(p_par_svg, "2/7"):
        results["video_pareidolia"] = str(p_par_vid)
        results["animated_svg_pareidolia"] = str(p_par_svg)
    else:
        t0 = time.perf_counter()
        print("[2/7] Rendering Bézier Pareidolia Film MP4 & Kinetic Animated SVG...", flush=True)
        v_par, svg_anim = render_pareidolia_bezier_video_and_svg(p_par_vid, p_par_svg)
        results["video_pareidolia"] = str(v_par)
        results["animated_svg_pareidolia"] = str(svg_anim)
        timings["video_pareidolia"] = round(time.perf_counter() - t0, 2)
        print(f"      Done in {timings['video_pareidolia']:.2f}s -> {v_par} & {svg_anim}", flush=True)

    # 3. String art loom
    p_str = out_dir / "03_string_art_loom.mp4"
    if _skip(p_str, "3/7"):
        results["video_string_art"] = str(p_str)
    else:
        t0 = time.perf_counter()
        print("[3/7] Rendering 280-Pin Silk String-Art Loom Video...", flush=True)
        v_str = render_string_art_loom_video(p_str)
        results["video_string_art"] = str(v_str)
        timings["video_string_art"] = round(time.perf_counter() - t0, 2)
        print(f"      Done in {timings['video_string_art']:.2f}s -> {v_str}", flush=True)

    # 4. Morphogenesis growth
    p_morph = out_dir / "04a_morphogenesis_growth.mp4"
    if _skip(p_morph, "4/7"):
        results["video_morphogenesis"] = str(p_morph)
    else:
        t0 = time.perf_counter()
        print("[4/7] Rendering Gray-Scott Morphogenesis Growth Video...", flush=True)
        v_morph = render_morphogenesis_video(p_morph)
        results["video_morphogenesis"] = str(v_morph)
        timings["video_morphogenesis"] = round(time.perf_counter() - t0, 2)
        print(f"      Done in {timings['video_morphogenesis']:.2f}s -> {v_morph}", flush=True)

    # 5. Falling sand symphony
    p_sand = out_dir / "04b_falling_sand_symphony.mp4"
    if _skip(p_sand, "5/7"):
        results["video_falling_sand"] = str(p_sand)
    else:
        t0 = time.perf_counter()
        print("[5/7] Rendering 1D Falling-Sand Nozzle Symphony Video...", flush=True)
        v_sand = render_falling_sand_video(p_sand)
        results["video_falling_sand"] = str(v_sand)
        timings["video_falling_sand"] = round(time.perf_counter() - t0, 2)
        print(f"      Done in {timings['video_falling_sand']:.2f}s -> {v_sand}", flush=True)

    # 6. Fourier eclipse pulse
    p_four = out_dir / "04c_fourier_eclipse_pulse.mp4"
    if _skip(p_four, "6/7"):
        results["video_fourier"] = str(p_four)
    else:
        t0 = time.perf_counter()
        print("[6/7] Rendering Fourier Phase-Flow Eclipse Video...", flush=True)
        v_four = render_fourier_eclipse_video(build_celestial_fourier_harmonics(), p_four)
        results["video_fourier"] = str(v_four)
        timings["video_fourier"] = round(time.perf_counter() - t0, 2)
        print(f"      Done in {timings['video_fourier']:.2f}s -> {v_four}", flush=True)

    # 7. Articulated cat
    p_cat_vid = out_dir / "06_cat_eating.mp4"
    p_cat_strip = out_dir / "06_cat_keyposes.png"
    if _skip(p_cat_vid, "7/7") and p_cat_strip.exists():
        results["video_cat_eating"] = str(p_cat_vid)
        results["cat_keyposes"] = str(p_cat_strip)
    else:
        t0 = time.perf_counter()
        print("[7/7] Rendering 3D Articulated Cat Eating MP4...", flush=True)
        render_cat_keypose_strip(p_cat_strip)
        render_cat_eating_video(p_cat_vid, width=480, height=300, num_frames=108, fps=24)
        results["cat_keyposes"] = str(p_cat_strip)
        results["video_cat_eating"] = str(p_cat_vid)
        timings["video_cat_eating"] = round(time.perf_counter() - t0, 2)
        print(f"      Done in {timings['video_cat_eating']:.2f}s -> {p_cat_vid}", flush=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"version": 2, "artifacts": {}, "authors": {}, "timings_sec": {}, "params": {}}
    if isinstance(manifest.get("artifacts"), dict):
        manifest["artifacts"].update(results)
    else:  # legacy flat manifest
        manifest.update(results)
    if timings:
        manifest.setdefault("timings_sec", {}).update(timings)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    gallery = generate_gallery_html(out_dir)
    print(f"\nAll videos generated successfully! Updated Gallery: {gallery}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    run_all_videos(args.out, skip_existing=args.skip_existing)
