"""Logit-Entropy Quadtree Painter.

Queries raw LLM softmax token probabilities (logits) across hierarchical 2D regions
without ever sampling discrete text output:
  - Region color = continuous probability-weighted mixture of candidate color tokens.
  - Subdivision trigger = Shannon entropy (model uncertainty) splits high-doubt
    boundaries (edges, silhouettes, focal subjects) into finer Quadtree levels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from genesis_llm.llm_client import LocalMaskedLMOracle, LogitProbeResult, shannon_entropy
from genesis_llm.utils import load_ui_font


COLOR_VOCAB: dict[str, tuple[int, int, int]] = {
    "black": (14, 18, 28),
    "navy": (20, 38, 86),
    "blue": (46, 108, 184),
    "teal": (36, 146, 152),
    "gold": (246, 198, 78),
    "orange": (235, 112, 52),
    "crimson": (188, 38, 44),
    "white": (244, 240, 232),
}


@dataclass
class QuadNode:
    """Single node in the adaptive logit-entropy Quadtree."""

    x: float
    y: float
    w: float
    h: float
    depth: int
    rgb: tuple[float, float, float]
    entropy: float
    top_token: str


def _spatial_zone_description(cx: float, cy: float) -> str:
    """Translate normalized coordinates into natural spatial phrasing for a text LLM."""
    vert = "top upper" if cy < 0.35 else ("middle horizon" if cy < 0.65 else "bottom lower")
    horiz = "left" if cx < 0.35 else ("center" if cx < 0.65 else "right")
    return f"{vert} {horiz}"


def build_roberta_contextual_probe(
    oracle: LocalMaskedLMOracle,
    scene_context_fn: Callable[[float, float], str],
) -> Callable[[float, float], LogitProbeResult]:
    """Create a live HuggingFace RoBERTa Masked-LM spatial logit probe."""
    candidates = list(COLOR_VOCAB.keys())
    cache: dict[tuple[int, int], LogitProbeResult] = {}

    def _probe(cx: float, cy: float) -> LogitProbeResult:
        key = (int(round(cx * 64)), int(round(cy * 64)))
        if key in cache:
            return cache[key]
        zone = _spatial_zone_description(cx, cy)
        local_desc = scene_context_fn(cx, cy)
        prompt = (
            f"In a dramatic painting ({zone}, x={cx:.2f}, y={cy:.2f}), "
            f"{local_desc} The dominant color is {{mask}}."
        )
        res = oracle.probe_candidates(prompt, candidates)
        cache[key] = res
        return res

    return _probe


def build_semantic_logit_probe() -> Callable[[float, float], LogitProbeResult]:
    """Offline LLM-authored spatial logit distribution for the dusk lighthouse scene.

    Models realistic token probability mixtures and sharp uncertainty spikes
    along silhouettes, horizon glare, beacon halo, and ocean reflections.
    """
    candidates = list(COLOR_VOCAB.keys())
    cache: dict[tuple[int, int], LogitProbeResult] = {}

    def _probe(cx: float, cy: float) -> LogitProbeResult:
        key = (int(round(cx * 128)), int(round(cy * 128)))
        if key in cache:
            return cache[key]

        # Base twilight logits (log-odds) before softmax
        scores = {c: -4.5 for c in candidates}

        # Vertical atmosphere & ocean split at horizon y = 0.62
        if cy < 0.62:
            t_sky = cy / 0.62
            scores["black"] += 2.2 * (1.0 - t_sky)
            scores["navy"] += 4.2 * (1.0 - t_sky * 0.7)
            scores["blue"] += 2.8 * math.sin(t_sky * math.pi)
            scores["orange"] += 3.8 * (t_sky ** 2.2)
            scores["gold"] += 2.2 * (t_sky ** 3.2)
        else:
            t_sea = (cy - 0.62) / 0.38
            scores["navy"] += 4.0 * (0.4 + 0.6 * t_sea)
            scores["teal"] += 3.1 * (1.0 - 0.5 * t_sea)
            scores["black"] += 2.5 * t_sea

        # Setting sun & smooth corona near (0.31, 0.43)
        d_sun = math.hypot(cx - 0.31, cy - 0.43)
        if d_sun < 0.28:
            sun_w = math.exp(-(d_sun ** 2) / 0.008)
            corona = math.exp(-(d_sun ** 2) / 0.032)
            scores["gold"] += 4.6 * sun_w
            scores["white"] += 3.6 * math.exp(-(d_sun ** 2) / 0.0022)
            scores["orange"] += 3.1 * corona

        # Reflective sunlight column on water ripples below sun
        if cy >= 0.62:
            spread = 0.03 + (cy - 0.62) * 0.18
            d_col = abs(cx - 0.31)
            if d_col < spread * 1.8:
                rip = 0.5 + 0.5 * math.sin(cy * 62.0 + cx * 14.0)
                w_ref = math.exp(-(d_col / spread) ** 2) * (0.55 + 0.45 * rip)
                scores["gold"] += 4.4 * w_ref
                scores["orange"] += 3.6 * w_ref

        # Lighthouse cliff & tapered tower near x=0.69, y in [0.22, 0.64]
        tower_half_w = 0.024 + max(0.0, (cy - 0.24) * 0.042)
        if 0.23 <= cy <= 0.65 and abs(cx - 0.69) < tower_half_w + 0.02:
            in_tower = abs(cx - 0.69) <= tower_half_w
            if in_tower:
                scores["black"] += 4.6
                scores["crimson"] += 3.5 if int((cy - 0.24) * 16) % 2 == 0 else 0.4
                scores["white"] += 3.1 if int((cy - 0.24) * 16) % 2 == 1 else 0.2
            else:
                # Boundary uncertainty spike along tower edge
                scores["black"] += 2.2
                scores["orange"] += 2.0

        # Lighthouse beacon glow at (0.69, 0.23)
        d_beacon = math.hypot(cx - 0.69, cy - 0.23)
        if d_beacon < 0.13:
            bw = math.exp(-(d_beacon ** 2) / 0.0022)
            scores["white"] += 5.2 * bw
            scores["gold"] += 4.8 * math.exp(-(d_beacon ** 2) / 0.0065)

        max_s = max(scores.values())
        exps = {k: math.exp(v - max_s) for k, v in scores.items()}
        z = sum(exps.values())
        probs = {k: v / z for k, v in exps.items()}
        top = max(probs, key=lambda k: probs[k])
        res = LogitProbeResult(probs, shannon_entropy(probs), top)
        cache[key] = res
        return res

    return _probe


def default_sunset_lighthouse_context(cx: float, cy: float) -> str:
    """Rich contextual spatial narrative guiding a pure text Masked-LM at (cx, cy)."""
    # Sun disc near (0.32, 0.42)
    d_sun = math.hypot(cx - 0.32, cy - 0.42)
    # Lighthouse tower near x=0.68, y in [0.22, 0.64]
    on_tower = abs(cx - 0.68) < 0.055 and 0.24 <= cy <= 0.64
    on_beacon = math.hypot(cx - 0.68, cy - 0.24) < 0.05

    if on_beacon:
        return "a blazing warm lantern lighthouse beacon shining brightly at dusk."
    if on_tower:
        return "a stark dark stone lighthouse silhouette and red-white tower standing against twilight."
    if d_sun < 0.09:
        return "the brilliant radiant golden core of the setting sun."
    if d_sun < 0.22:
        return "fiery glowing amber sunset clouds surrounding the sun."
    if cy < 0.32:
        return "the deep midnight starlit navy sky high overhead."
    if cy < 0.56:
        return "warm dusk sky fading between twilight blue and sunset orange."
    if 0.56 <= cy < 0.64:
        return "the glowing horizon line where sunset meets dark sea cliffs."
    # Reflective ocean below 0.64
    if abs(cx - 0.32) < 0.08 + (cy - 0.64) * 0.22:
        return "shimmering golden and orange sunlight reflecting across dark ocean ripples."
    return "deep dark navy and teal ocean water at night."


def render_logit_quadtree(
    probe_fn: Callable[[float, float], LogitProbeResult],
    size: int = 640,
    min_depth: int = 3,
    max_depth: int = 6,
    entropy_threshold: float = 0.72,
    use_roberta_baseline_calibration: bool = True,
) -> tuple[Image.Image, Image.Image, list[QuadNode]]:
    """Render an image purely from LLM logit distributions via Quadtree subdivision.

    Returns (smoothed_painting, three_panel_analysis, leaf_nodes).
    """
    candidates = list(COLOR_VOCAB.keys())
    leaves: list[QuadNode] = []

    # Optional baseline calibration removes token-frequency prior bias of masked LMs
    baseline: dict[str, float] = {c: 1.0 / len(candidates) for c in candidates}
    if use_roberta_baseline_calibration:
        samples = [probe_fn(x, y).probabilities for x in (0.15, 0.5, 0.85) for y in (0.15, 0.5, 0.85)]
        for c in candidates:
            baseline[c] = max(1e-4, sum(s[c] for s in samples) / len(samples))

    def _eval_node(x: float, y: float, w: float, h: float) -> tuple[tuple[float, float, float], float, str]:
        # Sample center + 4 jittered sub-points inside node to catch edges crossing the box
        pts = [
            (x + 0.5 * w, y + 0.5 * h),
            (x + 0.25 * w, y + 0.25 * h),
            (x + 0.75 * w, y + 0.25 * h),
            (x + 0.25 * w, y + 0.75 * h),
            (x + 0.75 * w, y + 0.75 * h),
        ]
        agg: dict[str, float] = {c: 0.0 for c in candidates}
        for px, py in pts:
            res = probe_fn(px, py)
            for c in candidates:
                # Calibrated pointwise mutual information lift
                lift = res.probabilities[c] / baseline[c] if use_roberta_baseline_calibration else res.probabilities[c]
                agg[c] += lift ** 1.45

        z = sum(agg.values())
        probs = {c: agg[c] / max(1e-9, z) for c in candidates}
        ent = shannon_entropy(probs)
        top = max(probs, key=lambda k: probs[k])

        r = sum(probs[c] * COLOR_VOCAB[c][0] for c in candidates)
        g = sum(probs[c] * COLOR_VOCAB[c][1] for c in candidates)
        b = sum(probs[c] * COLOR_VOCAB[c][2] for c in candidates)
        return (r, g, b), ent, top

    def _subdivide(x: float, y: float, w: float, h: float, depth: int) -> None:
        rgb, ent, top = _eval_node(x, y, w, h)
        # Also check corner disagreement to catch sharp boundary transitions
        c_tops = {
            probe_fn(x + 0.15 * w, y + 0.15 * h).top_label,
            probe_fn(x + 0.85 * w, y + 0.15 * h).top_label,
            probe_fn(x + 0.15 * w, y + 0.85 * h).top_label,
            probe_fn(x + 0.85 * w, y + 0.85 * h).top_label,
        }
        boundary_doubt = len(c_tops) > 1
        should_split = (depth < min_depth) or (
            depth < max_depth and (ent >= entropy_threshold or boundary_doubt)
        )
        if not should_split:
            leaves.append(QuadNode(x, y, w, h, depth, rgb, ent, top))
            return

        hw, hh = w * 0.5, h * 0.5
        _subdivide(x, y, hw, hh, depth + 1)
        _subdivide(x + hw, y, hw, hh, depth + 1)
        _subdivide(x, y + hh, hw, hh, depth + 1)
        _subdivide(x + hw, y + hh, hw, hh, depth + 1)

    _subdivide(0.0, 0.0, 1.0, 1.0, 0)

    # 1) Quadtree Mesh Panel & Raw Probability Canvas
    mesh_img = Image.new("RGB", (size, size), (12, 14, 18))
    mesh_draw = ImageDraw.Draw(mesh_img)
    prob_arr = np.zeros((size, size, 3), dtype=np.float32)
    ent_arr = np.zeros((size, size), dtype=np.float32)

    for node in leaves:
        x0 = int(round(node.x * size))
        y0 = int(round(node.y * size))
        x1 = int(round((node.x + node.w) * size))
        y1 = int(round((node.y + node.h) * size))
        col_i = tuple(int(np.clip(c, 0, 255)) for c in node.rgb)
        mesh_draw.rectangle([x0, y0, x1, y1], fill=col_i, outline=(28, 32, 40), width=1)
        prob_arr[y0:y1, x0:x1] = np.array(node.rgb, dtype=np.float32)
        ent_arr[y0:y1, x0:x1] = node.entropy

    # 2) Continuous C0 field via Delaunay triangulation over adaptive Quadtree centers
    # Eliminates square grid staircase artifacts while preserving dense edge sharpness!
    pts = np.array(
        [(n.x + 0.5 * n.w, n.y + 0.5 * n.h) for n in leaves], dtype=np.float64
    )
    vals = np.array([n.rgb for n in leaves], dtype=np.float64)
    # Add 4 corner anchors via nearest leaf so convex hull covers [0, 1]^2 cleanly
    near_fn = NearestNDInterpolator(pts, vals)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    pts_full = np.vstack([pts, corners])
    vals_full = np.vstack([vals, near_fn(corners)])

    lin_interp = LinearNDInterpolator(pts_full, vals_full)
    gy, gx = np.mgrid[0:size, 0:size]
    grid_xy = np.stack([gx.ravel() / float(size - 1), gy.ravel() / float(size - 1)], axis=-1)
    interp_vals = lin_interp(grid_xy)
    nan_mask = np.isnan(interp_vals[:, 0])
    if np.any(nan_mask):
        interp_vals[nan_mask] = near_fn(grid_xy[nan_mask])
    smooth_arr = interp_vals.reshape(size, size, 3).astype(np.float32)
    smooth_img = Image.fromarray(np.clip(smooth_arr, 0, 255).astype(np.uint8), mode="RGB")

    # 3) Entropy heatmap panel
    ent_norm = np.clip((ent_arr - ent_arr.min()) / max(1e-5, ent_arr.max() - ent_arr.min()), 0.0, 1.0)
    ent_u8 = (ent_norm * 255.0).astype(np.uint8)
    ent_col = cv2.cvtColor(cv2.applyColorMap(ent_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    ent_img = Image.fromarray(ent_col, mode="RGB")

    # Assemble 3-panel board
    pw = 360
    font = load_ui_font(13)
    board = Image.new("RGB", (pw * 3 + 40, pw + 48), (12, 14, 18))
    draw = ImageDraw.Draw(board)
    panels = [
        (mesh_img.resize((pw, pw), Image.Resampling.NEAREST), f"1. Adaptive Quadtree ({len(leaves)} Nodes)"),
        (ent_img.resize((pw, pw), Image.Resampling.BICUBIC), "2. LLM Doubt (Shannon Entropy Map)"),
        (smooth_img.resize((pw, pw), Image.Resampling.LANCZOS), "3. Continuous Logit Mixture Painting"),
    ]
    for i, (im, title) in enumerate(panels):
        px = 10 + i * (pw + 10)
        board.paste(im, (px, 36))
        draw.text((px + 8, 10), title, fill=(235, 225, 200), font=font)

    return smooth_img, board, leaves
