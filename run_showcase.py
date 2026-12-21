"""Unified Showcase Runner & CLI for Genesis-LLM Non-Pixel Image Synthesis.

Runs all novel LLM-to-Image paradigms and generates high-resolution outputs
plus progressive evolution strips inside ./outputs/.

Genomes are authored through :mod:`genesis_llm.author` (offline deterministic
art director by default; optional ``openai`` / ``gemini`` backends with strict
schema validation and automatic offline fallback).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from genesis_llm.author import author_genome
from genesis_llm.causal_4d import Causal4DRenderer, CausalWorldGenome
from genesis_llm.gallery import generate_gallery_html
from genesis_llm.llm_client import LocalMaskedLMOracle
from genesis_llm.logit_quadtree import (
    build_roberta_contextual_probe,
    build_semantic_logit_probe,
    default_sunset_lighthouse_context,
    render_logit_quadtree,
)
from genesis_llm.metrics import image_metrics
from genesis_llm.pareidolia_court import (
    PareidoliaGenome,
    PareidoliaSubject,
    SensoryCourtPainter,
)
from genesis_llm.physical_emergence import (
    MorphogenDNA,
    SandNozzleCommand,
    render_falling_sand,
    render_fourier_wave_painting,
    render_morphogenesis,
)
from genesis_llm.tomography_string import (
    build_llm_sinogram_scene,
    weave_string_art,
)


def build_celestial_fourier_harmonics(
    palette: list[list[float]] | None = None,
    max_k: int = 24,
) -> list[dict]:
    """Create a coarse-to-fine 2D Fourier wave spectrum forming an eclipse mandala."""
    gold = palette[0] if palette and len(palette) > 0 else [1.25, 0.68, 0.30]
    blue = palette[1] if palette and len(palette) > 1 else [0.22, 0.60, 1.05]
    mid_end = max(10, min(int(max_k), 14))
    harmonics: list[dict] = [
        # Deep cosmic indigo baseline + subtle vertical twilight gradient
        {"kx": 0.0, "ky": 0.0, "phase": 0.0, "amp": [-0.85, -0.78, -0.45]},
        {"kx": 0.0, "ky": 0.5, "phase": 0.6, "amp": [-0.30, -0.15, 0.28]},
        {"kx": 0.0, "ky": 1.0, "phase": 1.57, "amp": [0.35, 0.10, -0.15]},
        {"kx": 1.0, "ky": 0.0, "phase": 0.0, "amp": [-0.25, -0.20, 0.05]},
        {"kx": 1.0, "ky": 1.0, "phase": 0.78, "amp": [0.18, 0.12, 0.22]},
        {"kx": -1.0, "ky": 1.0, "phase": 0.78, "amp": [0.18, 0.12, 0.22]},
    ]
    # Mid frequencies: concentric celestial eclipse interference rings
    for k in range(2, mid_end):
        for ang_idx in range(8):
            ang = ang_idx * math.pi / 8.0
            kx = k * math.cos(ang)
            ky = k * math.sin(ang)
            amp_scale = 0.26 / (1.0 + 0.30 * k)
            phase = -2.0 * math.pi * (kx * 0.5 + ky * 0.5) + (math.pi if k % 2 == 0 else 0.0)
            tint = gold if k % 2 == 1 else blue
            col = [amp_scale * tint[0], amp_scale * tint[1] * 0.9, amp_scale * tint[2] * 0.9]
            harmonics.append({"kx": kx, "ky": ky, "phase": phase, "amp": col})

    # High frequencies: golden radial shimmer & razor-sharp solar corona filaments
    for k in range(mid_end, max(mid_end + 2, int(max_k))):
        for ang_idx in range(16):
            ang = ang_idx * math.pi / 8.0
            kx = k * math.cos(ang)
            ky = k * math.sin(ang)
            phase = -2.0 * math.pi * (kx * 0.5 + ky * 0.5)
            w = 0.14 / max(1.0, k - 7.5)
            harmonics.append(
                {
                    "kx": kx,
                    "ky": ky,
                    "phase": phase,
                    "amp": [w * gold[0], w * gold[1] * 0.9, w * gold[2] * 0.8],
                }
            )

    return harmonics


def _causal_genome_from_dict(data: dict[str, Any]) -> CausalWorldGenome:
    return CausalWorldGenome(**data)


def _pareidolia_genome_from_dict(data: dict[str, Any]) -> PareidoliaGenome:
    subjects = [PareidoliaSubject(**s) for s in data.get("subjects", [])]
    payload = {k: v for k, v in data.items() if k != "subjects"}
    for key in ("sky_top", "sky_horizon", "ground_color", "light_dir_2d"):
        if key in payload and isinstance(payload[key], list):
            payload[key] = tuple(payload[key])
    return PareidoliaGenome(subjects=subjects, **payload)


def _morph_dna_from_dict(data: dict[str, Any]) -> MorphogenDNA:
    payload = dict(data)
    payload["seed_points"] = [tuple(p) for p in payload.get("seed_points", [])]
    return MorphogenDNA(**payload)


def _sand_commands_from_list(data: list[dict[str, Any]]) -> list[SandNozzleCommand]:
    out: list[SandNozzleCommand] = []
    for c in data:
        payload = dict(c)
        if isinstance(payload.get("color"), list):
            payload["color"] = tuple(payload["color"])
        out.append(SandNozzleCommand(**payload))
    return out


def run_all(
    out_dir: Path,
    include_roberta: bool = True,
    scene: str = "",
    backend: str = "offline",
    seed: int = 42,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Execute all 5 non-pixel LLM-to-Image paradigms and save results."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}
    timings: dict[str, float] = {}
    authors: dict[str, dict[str, Any]] = {}

    def _record_author(paradigm: str, res: Any) -> None:
        entry: dict[str, Any] = {"backend": res.backend, "seed": res.seed}
        if res.meta:
            entry["meta"] = res.meta
        authors[paradigm] = entry

    # 1. 4D Causal Simulation (History-to-Pixels)
    t0 = time.perf_counter()
    print(f"[1/5] Running 4D Causal Simulation Renderer... (scene={scene!r}, backend={backend})", flush=True)
    causal_res = author_genome("causal_4d", scene, backend=backend, seed=seed)
    _record_author("causal_4d", causal_res)
    genome_4d = _causal_genome_from_dict(causal_res.genome)
    renderer_4d = Causal4DRenderer(genome_4d)
    causal_final = renderer_4d.render_act(width=960, height=560, act=4)
    causal_strip = renderer_4d.render_causal_strip(panel_width=460, panel_height=280)
    p_4d = out_dir / "01_causal_4d_final.png"
    p_4d_strip = out_dir / "01_causal_4d_timeline.png"
    causal_final.save(p_4d)
    causal_strip.save(p_4d_strip)
    artifacts["causal_4d_final"] = str(p_4d)
    artifacts["causal_4d_timeline"] = str(p_4d_strip)
    timings["causal_4d"] = round(time.perf_counter() - t0, 2)
    print(f"      Done in {timings['causal_4d']:.2f}s [{causal_res.backend}] -> {p_4d}", flush=True)

    # 2. Iterative Pareidolia & Blind Sensory Courtroom (Quadratic Bézier Splatting)
    t0 = time.perf_counter()
    print("[2/5] Running Quadratic Bézier Splatting & Closed-Loop Residual Spawning...", flush=True)
    par_res = author_genome("pareidolia", scene, backend=backend, seed=seed)
    _record_author("pareidolia", par_res)
    torii_genome = _pareidolia_genome_from_dict(par_res.genome)
    painter = SensoryCourtPainter(torii_genome, seed=seed)
    p_par_svg = out_dir / "02_pareidolia_torii.svg"
    par_final, par_strip, par_hist = painter.evolve(
        train_w=180, train_h=120, out_w=1200, out_h=800, steps=160, svg_path=p_par_svg
    )
    p_par = out_dir / "02_pareidolia_torii_final.png"
    p_par_strip = out_dir / "02_pareidolia_evolution.png"
    par_final.save(p_par)
    par_strip.save(p_par_strip)
    artifacts["pareidolia_final"] = str(p_par)
    artifacts["pareidolia_evolution"] = str(p_par_strip)
    artifacts["pareidolia_svg"] = str(p_par_svg)
    timings["pareidolia"] = round(time.perf_counter() - t0, 2)
    print(
        f"      Done in {timings['pareidolia']:.2f}s [{par_res.backend}] (losses: {par_hist[-1]}) -> {p_par} & {p_par_svg}",
        flush=True,
    )

    # 3. Linguistic CT-Scan (Radon Tomography) & 280-Pin String Art
    t0 = time.perf_counter()
    print("[3/5] Running Linguistic Radon Tomography & 280-Pin String Art...", flush=True)
    density, _, _ = build_llm_sinogram_scene(size=256)
    str_res = weave_string_art(density, num_pins=280, num_strings=2600, out_size=840)
    p_str = out_dir / "03_string_art_owl.png"
    p_str_panel = out_dir / "03_radon_tomography_panel.png"
    str_res.thread_image.save(p_str)
    str_res.comparison_panel.save(p_str_panel)
    (out_dir / "03_string_pin_sequence.json").write_text(
        json.dumps({"pin_count": len(str_res.pin_sequence), "first_120_pins": str_res.pin_sequence[:120]}, indent=2),
        encoding="utf-8",
    )
    artifacts["string_art"] = str(p_str)
    artifacts["radon_panel"] = str(p_str_panel)
    timings["string_art"] = round(time.perf_counter() - t0, 2)
    print(f"      Done in {timings['string_art']:.2f}s ({len(str_res.pin_sequence)} chords) -> {p_str}", flush=True)

    # 4. 1D-to-2D Physical Emergence (Morphogenesis + Falling Sand + Fourier Waves)
    t0 = time.perf_counter()
    print("[4/5] Running Physical Emergence (Morphogenesis, Falling Sand, Fourier Waves)...", flush=True)

    morph_res = author_genome("morphogenesis", scene, backend=backend, seed=seed)
    _record_author("morphogenesis", morph_res)
    morpho_img = render_morphogenesis(_morph_dna_from_dict(morph_res.genome), out_size=768)
    p_morph = out_dir / "04a_morphogenesis_coral.png"
    morpho_img.save(p_morph)

    sand_res = author_genome("falling_sand", scene, backend=backend, seed=seed)
    _record_author("falling_sand", sand_res)
    sand_img = render_falling_sand(_sand_commands_from_list(sand_res.genome), out_size=(900, 600))
    p_sand = out_dir / "04b_falling_sand_desert.png"
    sand_img.save(p_sand)

    four_res = author_genome("fourier", scene, backend=backend, seed=seed)
    _record_author("fourier", four_res)
    four_genome = four_res.genome
    harmonics = build_celestial_fourier_harmonics(
        palette=four_genome.get("palette") if isinstance(four_genome, dict) else None,
        max_k=int(four_genome.get("max_k", 24)) if isinstance(four_genome, dict) else 24,
    )
    fourier_img, fourier_strip = render_fourier_wave_painting(harmonics, size=720)
    p_fourier = out_dir / "04c_fourier_eclipse.png"
    p_fourier_strip = out_dir / "04c_fourier_progression.png"
    fourier_img.save(p_fourier)
    fourier_strip.save(p_fourier_strip)
    artifacts["morphogenesis"] = str(p_morph)
    artifacts["falling_sand"] = str(p_sand)
    artifacts["fourier_final"] = str(p_fourier)
    artifacts["fourier_progression"] = str(p_fourier_strip)
    timings["physical_emergence"] = round(time.perf_counter() - t0, 2)
    print(f"      Done in {timings['physical_emergence']:.2f}s", flush=True)

    # 5. Logit-Entropy Quadtree Painting
    t0 = time.perf_counter()
    probe = None
    backend_label = "Semantic Logit-Field Oracle"
    if include_roberta:
        try:
            print("[5/5] Trying local RoBERTa Masked-LM logit oracle...", flush=True)
            oracle = LocalMaskedLMOracle("FacebookAI/roberta-base", allow_download=allow_download)
            oracle.probe_candidates("The sky color is {mask}.", ["blue", "gold"])
            probe = build_roberta_contextual_probe(oracle, default_sunset_lighthouse_context)
            backend_label = "Local RoBERTa Masked-LM"
        except Exception as exc:
            print(
                f"      RoBERTa weights unavailable locally ({type(exc).__name__}); using offline semantic logit field.",
                flush=True,
            )

    if probe is None:
        print("[5/5] Running Logit-Entropy Quadtree with Semantic Logit-Field Oracle...", flush=True)
        probe = build_semantic_logit_probe()

    quad_smooth, quad_board, leaves = render_logit_quadtree(
        probe,
        size=800,
        min_depth=3,
        max_depth=8,
        entropy_threshold=0.36,
        use_roberta_baseline_calibration=(backend_label == "Local RoBERTa Masked-LM"),
    )
    p_quad = out_dir / "05_logit_quadtree_painting.png"
    p_quad_board = out_dir / "05_logit_quadtree_analysis.png"
    quad_smooth.save(p_quad)
    quad_board.save(p_quad_board)
    artifacts["logit_quadtree_painting"] = str(p_quad)
    artifacts["logit_quadtree_board"] = str(p_quad_board)
    timings["logit_quadtree"] = round(time.perf_counter() - t0, 2)
    authors["logit_quadtree"] = {"backend": backend_label, "seed": seed}
    print(
        f"      Done in {timings['logit_quadtree']:.2f}s ({backend_label}, {len(leaves)} Quadtree nodes) -> {p_quad_board}",
        flush=True,
    )

    # Quality fingerprint evaluated on final PNGs (sharpness, contrast, entropy, edges...)
    quality: dict[str, dict[str, float]] = {}
    for key, rel in artifacts.items():
        path = Path(rel)
        if path.suffix.lower() == ".png" and path.exists():
            quality[path.name] = image_metrics(path)
    (out_dir / "quality_metrics.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    return {
        "version": 2,
        "artifacts": artifacts,
        "authors": authors,
        "timings_sec": timings,
        "params": {"scene": scene, "backend": backend, "seed": seed},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Genesis-LLM Novel Image Synthesis Showcase")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--scene", type=str, default="", help="Optional scene prompt for the LLM art director")
    parser.add_argument("--backend", type=str, default="offline", choices=["offline", "openai", "gemini"], help="Genome authoring backend")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for genome authoring")
    parser.add_argument("--skip-roberta", action="store_true", help="Skip local RoBERTa Masked-LM logit run")
    parser.add_argument("--allow-download", action="store_true", help="Allow HuggingFace to download RoBERTa weights")
    args = parser.parse_args()
    manifest = run_all(
        args.out,
        include_roberta=not args.skip_roberta,
        scene=args.scene,
        backend=args.backend,
        seed=args.seed,
        allow_download=args.allow_download,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    gallery_path = generate_gallery_html(args.out)
    print(f"\nAll paradigms completed successfully! Gallery: {gallery_path}", flush=True)


if __name__ == "__main__":
    main()
