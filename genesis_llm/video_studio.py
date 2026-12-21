"""Genesis-LLM Video Studio: Non-Pixel AI Video Synthesis.

Converts each non-pixel LLM image paradigm into temporally coherent H.264 MP4
videos (and native Animated SVG) without frame-by-frame pixel flickering:
  1. 4D Causal Time-Lapse: caches 3D G-buffer once, then evolves 100 years of
     erosion, rising floodwaters, rain ripples, and rotating volumetric beam.
  2. Pareidolia Bézier Film + Animated SVG: renders chaos-to-order curve
     trajectories followed by kinetic Layer-2 wind/boat/ripple motion.
  3. 1D-to-2D Loom & Physical Emergence Pack: real-time silk string weaving,
     Gray-Scott coral growth, falling-sand pouring, and Fourier phase flow.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from genesis_llm.causal_4d import (
    Causal4DRenderer,
    CausalWorldGenome,
    _smoothstep,
    default_lighthouse_genome,
    fbm_2d,
    value_noise_2d,
)
from genesis_llm.pareidolia_court import (
    PareidoliaGenome,
    SensoryCourtPainter,
    default_torii_pareidolia_genome,
)
from genesis_llm.physical_emergence import (
    MorphogenDNA,
    SandNozzleCommand,
    _laplacian_periodic,
    default_desert_sand_symphony,
)
from genesis_llm.tomography_string import build_llm_sinogram_scene, weave_string_art


def write_mp4(
    frames: Iterable[np.ndarray],
    out_path: Path,
    fps: int = 24,
    crf: int = 19,
) -> Path:
    """Encode RGB uint8 frames into a widely compatible H.264 (yuv420p) MP4."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out_path), mode="w")
    stream = None
    try:
        for frame in frames:
            h, w = frame.shape[:2]
            # yuv420p requires even width and height
            ew, eh = w - (w % 2), h - (h % 2)
            rgb = frame[:eh, :ew]
            if stream is None:
                stream = container.add_stream("libx264", rate=fps)
                stream.width = ew
                stream.height = eh
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": str(crf), "preset": "medium"}
            av_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        if stream is not None:
            for packet in stream.encode():
                container.mux(packet)
    finally:
        container.close()
    return out_path


def render_morphogenesis_video(
    out_path: Path,
    dna: MorphogenDNA | None = None,
    out_size: int = 640,
    fps: int = 24,
) -> Path:
    """Render Gray-Scott biological growth with orbiting 3D relief lighting."""
    dna = dna or MorphogenDNA(size=280, steps=2200)
    n = dna.size
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    dx, dy = x - 0.5, y - 0.5
    r = np.sqrt(dx * dx + dy * dy)
    angle = np.arctan2(dy, dx)

    spiral = 0.5 + 0.5 * np.sin(r * 18.0 - angle * 3.0)
    t_rad = np.clip(r * 1.45, 0.0, 1.0)
    feed = dna.feed_center * (1.0 - t_rad) + dna.feed_edge * t_rad + (spiral - 0.5) * 0.005
    kill = dna.kill_center * (1.0 - t_rad) + dna.kill_edge * t_rad - (spiral - 0.5) * 0.0018

    u = np.ones((n, n), dtype=np.float32)
    v = np.zeros((n, n), dtype=np.float32)
    rng = np.random.default_rng(42)
    for sx, sy, sr in dna.seed_points:
        mask = np.sqrt((x - sx) ** 2 + (y - sy) ** 2) < sr
        u[mask] = 0.50
        v[mask] = 0.25 + rng.uniform(0.0, 0.08, size=np.count_nonzero(mask)).astype(np.float32)
    for ring_r in (0.17, 0.30, 0.42):
        ring = (np.abs(r - ring_r) < 0.009) & (np.sin(angle * 7.0 + ring_r * 12.0) > -0.25)
        u[ring] = 0.50
        v[ring] = 0.25 + rng.uniform(0.0, 0.06, size=np.count_nonzero(ring)).astype(np.float32)

    abyss = np.array([0.025, 0.055, 0.125], dtype=np.float32)
    teal = np.array([0.06, 0.40, 0.50], dtype=np.float32)
    coral = np.array([0.95, 0.38, 0.24], dtype=np.float32)
    gold = np.array([1.00, 0.90, 0.62], dtype=np.float32)

    frames: list[np.ndarray] = []
    capture_every = max(1, dna.steps // 110)

    def _shade_v(v_grid: np.ndarray, light_ang: float) -> np.ndarray:
        height = cv2.GaussianBlur(v_grid, (0, 0), sigmaX=1.1)
        gy, gx = np.gradient(height * 18.0)
        normals = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
        ldir = np.array([math.cos(light_ang) * 0.72, math.sin(light_ang) * 0.72, 0.70], dtype=np.float32)
        ldir /= np.linalg.norm(ldir)
        hvec = ldir + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        hvec /= np.linalg.norm(hvec)
        ndotl = np.clip(np.sum(normals * ldir, axis=-1), 0.0, 1.0)
        spec = np.clip(np.sum(normals * hvec, axis=-1), 0.0, 1.0) ** 32.0

        vmax = max(0.28, float(height.max()))
        vn = np.clip((height - float(height.min())) / vmax, 0.0, 1.0)
        vv = np.power(vn, 0.82)
        t1 = np.clip(vv * 2.2, 0.0, 1.0)[..., None]
        c1 = abyss * (1.0 - t1) + teal * t1
        t2 = np.clip((vv - 0.32) / 0.42, 0.0, 1.0)[..., None]
        c2 = c1 * (1.0 - t2) + coral * t2
        t3 = np.clip((vv - 0.70) / 0.30, 0.0, 1.0)[..., None]
        base = c2 * (1.0 - t3) + gold * t3
        local_m = cv2.GaussianBlur(height, (0, 0), sigmaX=9.0)
        crevice = np.clip((height - local_m) * 22.0, 0.0, 1.0)
        lit = base * (0.33 + 0.84 * ndotl[..., None]) * (0.86 + 0.14 * crevice[..., None])
        lit = lit + np.array([1.0, 0.93, 0.80], dtype=np.float32) * spec[..., None] * 0.55
        hot = np.clip((vn - 0.55) / 0.45, 0.0, 1.0) ** 2
        bloom = cv2.GaussianBlur(hot.astype(np.float32), (0, 0), sigmaX=max(2.0, n / 90.0))
        lit = lit + bloom[..., None] * np.array([0.95, 0.42, 0.18], dtype=np.float32) * 0.32
        lit = np.clip(lit, 0.0, 1.0)
        return cv2.resize((lit * 255.0).astype(np.uint8), (out_size, out_size), interpolation=cv2.INTER_CUBIC)

    for step in range(dna.steps):
        lu = _laplacian_periodic(u)
        lv = _laplacian_periodic(v)
        uvv = u * v * v
        u += (0.16 * lu - uvv + feed * (1.0 - u))
        v += (0.08 * lv + uvv - (feed + kill) * v)
        if step % capture_every == 0:
            ang = -2.2 + (step / float(dna.steps)) * math.tau
            frames.append(_shade_v(v, ang))

    # Brief hold on final coral ecosystem while light sweeps smoothly
    for k in range(18):
        ang = -2.2 + math.tau + k * 0.06
        frames.append(_shade_v(v, ang))

    return write_mp4(frames, out_path, fps=fps)


def render_fourier_eclipse_video(
    harmonics: list[dict],
    out_path: Path,
    size: int = 640,
    fps: int = 30,
) -> Path:
    """Render coarse-to-fine Fourier wave emergence followed by radial phase-flow pulse."""
    y = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]

    kxs = np.array([float(h["kx"]) for h in harmonics], dtype=np.float32)
    kys = np.array([float(h["ky"]) for h in harmonics], dtype=np.float32)
    phases = np.array([float(h.get("phase", 0.0)) for h in harmonics], dtype=np.float32)
    amps = np.array([h["amp"] for h in harmonics], dtype=np.float32)
    freqs = np.sqrt(kxs * kxs + kys * kys)

    # Precompute spatial dot products 2*pi*(kx*x + ky*y) across harmonics in chunks
    frames: list[np.ndarray] = []

    def _eval_harmonics(phase_shift: np.ndarray, weights: np.ndarray) -> np.ndarray:
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        for i in range(len(harmonics)):
            if weights[i] <= 1e-4:
                continue
            wave = np.cos(2.0 * math.pi * (kxs[i] * x + kys[i] * y) + phases[i] + phase_shift[i])
            canvas += wave[..., None] * (amps[i] * weights[i])
        vis = np.clip(0.5 + 0.5 * np.tanh(canvas), 0.0, 1.0)
        return (vis * 255.0).astype(np.uint8)

    # Act I (60 frames = 2.0s): Waves fade in smoothly from low -> high frequency
    n_harm = len(harmonics)
    for f_idx in range(60):
        prog = (f_idx + 1) / 60.0
        cutoff = prog * n_harm
        weights = np.clip(cutoff - np.arange(n_harm, dtype=np.float32), 0.0, 1.0)
        frames.append(_eval_harmonics(np.zeros(n_harm, dtype=np.float32), weights))

    # Act II (120 frames = 4.0s): Continuous radial wave pulse (seamless loop)
    ones = np.ones(n_harm, dtype=np.float32)
    for f_idx in range(120):
        t_loop = f_idx / 120.0
        # Non-DC radial frequencies flow outward smoothly in phase
        shift = np.where(freqs > 1.2, -t_loop * math.tau * np.round(np.maximum(1.0, freqs * 0.25)), 0.0)
        frames.append(_eval_harmonics(shift, ones))

    return write_mp4(frames, out_path, fps=fps)


def render_string_art_loom_video(
    out_path: Path,
    pin_sequence: list[int] | None = None,
    num_pins: int = 280,
    size: int = 720,
    fps: int = 24,
) -> Path:
    """Animate 1D silk-thread string art weaving with a glowing active needle spark."""
    if pin_sequence is None:
        density, _, _ = build_llm_sinogram_scene(size=256)
        res = weave_string_art(density, num_pins=num_pins, num_strings=2600, out_size=size)
        pin_sequence = res.pin_sequence

    angles = np.linspace(0.0, 2.0 * math.pi, num_pins, endpoint=False)
    center = size * 0.5
    radius = size * 0.455
    pins = [
        (int(round(center + radius * math.cos(a))), int(round(center + radius * math.sin(a))))
        for a in angles
    ]

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rad_dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2) / radius
    vignette = np.clip(1.0 - 0.35 * (rad_dist ** 2), 0.55, 1.0)[..., None]
    bg = (np.full((size, size, 3), (10.0, 12.0, 18.0), dtype=np.float32) * vignette)

    base_canvas = bg.copy()
    thread_acc = np.zeros((size, size, 3), dtype=np.float32)

    # Pre-draw brass pin ring once onto an overlay
    pin_layer = np.zeros((size, size, 3), dtype=np.uint8)
    for px, py in pins:
        cv2.circle(pin_layer, (px, py), 2, (205, 174, 102), -1, lineType=cv2.LINE_AA)
    pin_mask = np.any(pin_layer > 0, axis=-1)[..., None]

    total_chords = max(1, len(pin_sequence) - 1)
    # 125 progressive weaving frames with accelerating chord cadence + 19 hold frames
    num_weave_frames = 125
    progress_curve = np.linspace(0.0, 1.0, num_weave_frames) ** 1.55
    chord_targets = np.unique(np.round(progress_curve * total_chords).astype(int))

    frames: list[np.ndarray] = []
    drawn = 0
    for target_idx in chord_targets:
        while drawn < target_idx:
            p0 = pins[pin_sequence[drawn]]
            p1 = pins[pin_sequence[drawn + 1]]
            t = drawn / float(total_chords)
            col = (1.0 - t) * np.array([255.0, 206.0, 124.0]) + t * np.array([218.0, 235.0, 255.0])
            mask = np.zeros((size, size), dtype=np.uint8)
            cv2.line(mask, p0, p1, 255, thickness=1, lineType=cv2.LINE_AA)
            thread_acc += (mask.astype(np.float32) / 255.0)[..., None] * (0.28 * col)
            drawn += 1

        frame = np.clip(base_canvas + thread_acc, 0, 255).astype(np.uint8)
        frame = np.where(pin_mask, pin_layer, frame)
        # Highlight current active weaving chord & bright pin needle spark
        if drawn > 0:
            pa = pins[pin_sequence[drawn - 1]]
            pb = pins[pin_sequence[drawn]]
            cv2.line(frame, pa, pb, (255, 244, 210), thickness=1, lineType=cv2.LINE_AA)
            cv2.circle(frame, pb, 5, (255, 236, 165), -1, lineType=cv2.LINE_AA)
        frames.append(frame)

    final_frame = np.clip(base_canvas + thread_acc, 0, 255).astype(np.uint8)
    final_frame = np.where(pin_mask, pin_layer, final_frame)
    for _ in range(24):
        frames.append(final_frame)

    return write_mp4(frames, out_path, fps=fps)


def render_falling_sand_video(
    out_path: Path,
    commands: list[SandNozzleCommand] | None = None,
    width: int = 300,
    height: int = 200,
    total_steps: int = 660,
    out_size: tuple[int, int] = (600, 400),
    fps: int = 24,
) -> Path:
    """Capture live 1D nozzle pouring and desert dune avalanches as an MP4 video."""
    commands = commands or default_desert_sand_symphony()
    sand = np.zeros((height, width, 3), dtype=np.uint8)
    occupied = np.zeros((height, width), dtype=bool)
    rng = np.random.default_rng(7)

    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    sky_top = np.array([14, 19, 44], dtype=np.float32)[None, None, :]
    sky_bot = np.array([224, 118, 68], dtype=np.float32)[None, None, :]
    sky = np.broadcast_to(sky_top * (1.0 - y_norm) + sky_bot * y_norm, (height, width, 3)).copy()

    yy, xx = np.mgrid[0:height, 0:width]
    star_mask = (rng.random((height, width)) > 0.9965) & (yy < height * 0.48)
    sky[star_mask] = np.clip(sky[star_mask] + 185.0, 0.0, 255.0)
    moon_d = np.sqrt((xx - width * 0.76) ** 2 + (yy - height * 0.22) ** 2)
    bite_d = np.sqrt((xx - width * 0.778) ** 2 + (yy - height * 0.205) ** 2)
    moon_glow = np.exp(-moon_d / 26.0)[..., None] * np.array([255, 220, 160], dtype=np.float32) * 0.45
    crescent = np.clip(1.0 - (moon_d - 13.0), 0.0, 1.0) * np.clip((bite_d - 11.5), 0.0, 1.0)
    moon_disc = crescent[..., None] * np.array([255, 245, 215], dtype=np.float32)
    sky = np.clip(sky + moon_glow + moon_disc, 0.0, 255.0).astype(np.uint8)

    def _step_physics(passes: int = 2) -> None:
        for _ in range(passes):
            for r in range(height - 2, -1, -1):
                occ_row = occupied[r]
                if not np.any(occ_row):
                    continue
                below_empty = occ_row & (~occupied[r + 1])
                if np.any(below_empty):
                    idx = np.flatnonzero(below_empty)
                    occupied[r + 1, idx] = True
                    occupied[r, idx] = False
                    sand[r + 1, idx] = sand[r, idx]
                    sand[r, idx] = 0
                rem = occupied[r] & occupied[r + 1]
                if np.any(rem):
                    idx = np.flatnonzero(rem)
                    go_left = rng.random(len(idx)) < 0.5
                    for pos, left_first in zip(idx, go_left):
                        for d in ((-1, 1) if left_first else (1, -1)):
                            nx = pos + d
                            if 0 <= nx < width and not occupied[r + 1, nx]:
                                occupied[r + 1, nx] = True
                                occupied[r, pos] = False
                                sand[r + 1, nx] = sand[r, pos]
                                sand[r, pos] = 0
                                break

    def _compose_frame(nozzle_xs: list[tuple[int, tuple[int, int, int]]]) -> np.ndarray:
        top_row = np.argmax(occupied, axis=0).astype(np.float32)
        has_sand = np.any(occupied, axis=0)
        top_row = np.where(has_sand, top_row, float(height))
        slope_x = np.gradient(cv2.GaussianBlur(top_row[None, :], (5, 1), 1.2)[0])
        depth_below = np.maximum(np.arange(height, dtype=np.float32)[:, None] - top_row[None, :], 0.0)
        surf_w = np.exp(-depth_below / 14.0)
        ridge = np.clip(1.0 - slope_x[None, :] * 0.24, 0.58, 1.32)
        lit_sand = np.clip(sand.astype(np.float32) * (1.0 + (ridge - 1.0) * surf_w)[..., None], 0, 255).astype(np.uint8)
        comp = np.where(occupied[..., None], lit_sand, sky).copy()
        for nx, col in nozzle_xs:
            cv2.circle(comp, (nx, 4), 3, col, -1)
        return cv2.resize(comp, out_size, interpolation=cv2.INTER_CUBIC)

    frames: list[np.ndarray] = []
    capture_every = max(1, total_steps // 105)
    for step in range(total_steps):
        t = step / float(total_steps)
        active_nozzles: list[tuple[int, tuple[int, int, int]]] = []
        for cmd in commands:
            if not (cmd.t_start <= t <= cmd.t_end):
                continue
            local_t = (t - cmd.t_start) / max(1e-5, cmd.t_end - cmd.t_start)
            if cmd.x_fn == "sinusoidal":
                cx = cmd.x_center + cmd.x_amp * math.sin(local_t * cmd.freq * math.tau)
            elif cmd.x_fn == "sweep":
                cx = cmd.x_center + cmd.x_amp * (2.0 * local_t - 1.0)
            else:
                cx = cmd.x_center
            px = int(np.clip(cx * width, 2, width - 3))
            active_nozzles.append((px, cmd.color))
            for dx in range(-cmd.radius, cmd.radius + 1):
                nx = px + dx
                if 0 <= nx < width and not occupied[2, nx]:
                    if rng.random() < 0.72 * cmd.density_rate:
                        jitter = rng.integers(-10, 11, size=3)
                        occupied[2, nx] = True
                        sand[2, nx] = np.clip(np.array(cmd.color, dtype=np.int32) + jitter, 0, 255).astype(np.uint8)
        _step_physics(passes=2)
        if step % capture_every == 0:
            frames.append(_compose_frame(active_nozzles))

    # Settle final grains smoothly over 24 frames
    for _ in range(24):
        _step_physics(passes=8)
        frames.append(_compose_frame([]))

    return write_mp4(frames, out_path, fps=fps)



def render_causal_4d_timelapse_video(
    out_path: Path,
    genome: CausalWorldGenome | None = None,
    width: int = 720,
    height: int = 404,
    num_frames: int = 120,
    fps: int = 24,
) -> Path:
    """Render a 100-year 4D Causal Time-Lapse MP4 by caching static 3D geometry once."""
    genome = genome or default_lighthouse_genome()
    renderer = Causal4DRenderer(genome)

    # Render slightly larger G-buffer (768x432) for a smooth Ken Burns push-in
    gw, gh = 768, 432
    ro_val = np.array(genome.cam_pos, dtype=np.float32)
    target = np.array(genome.cam_target, dtype=np.float32)
    fwd = target - ro_val
    fwd /= np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)

    aspect = gw / float(gh)
    fov_scale = math.tan(math.radians(genome.fov_deg) * 0.5)
    u = np.linspace(-aspect * fov_scale, aspect * fov_scale, gw, dtype=np.float32)
    v = np.linspace(fov_scale, -fov_scale, gh, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    rd = uu[..., None] * right + vv[..., None] * up + fwd
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)

    # 1) Cache static 3D geometry, normals, ambient occlusion & sun shadows ONCE
    max_dist = 34.0
    t = np.zeros((gh, gw), dtype=np.float32)
    hit = np.zeros((gh, gw), dtype=bool)
    hit_mat = np.zeros((gh, gw), dtype=np.int32)
    active = np.ones((gh, gw), dtype=bool)
    for _ in range(70):
        if not np.any(active):
            break
        p_act = ro_val + t[active, None] * rd[active]
        d_act, m_act = renderer.eval_scene(p_act)
        thresh = 0.002 + 0.0012 * t[active]
        is_hit = d_act < thresh
        is_miss = (t[active] + d_act) > max_dist
        idx = np.argwhere(active)
        hit_idx = idx[is_hit]
        if len(hit_idx) > 0:
            hit[hit_idx[:, 0], hit_idx[:, 1]] = True
            hit_mat[hit_idx[:, 0], hit_idx[:, 1]] = m_act[is_hit]
        cont = ~(is_hit | is_miss)
        cont_idx = idx[cont]
        t_next = t[active][cont] + np.maximum(d_act[cont], 0.015)
        active.fill(False)
        if len(cont_idx) > 0:
            active[cont_idx[:, 0], cont_idx[:, 1]] = True
            t[cont_idx[:, 0], cont_idx[:, 1]] = t_next

    solid_t_base = np.where(hit, t, max_dist)
    p_hit = ro_val + t[hit, None] * rd[hit]
    n_hit = renderer.calc_normal(p_hit)
    ao_hit = renderer.calc_ao(p_hit, n_hit)
    mat_hit = hit_mat[hit]
    rd_hit = rd[hit]

    sun_d = np.array(genome.sun_dir, dtype=np.float32)
    sun_d /= np.linalg.norm(sun_d)
    sun_shad = renderer.calc_shadow(p_hit + n_hit * 0.025, np.broadcast_to(sun_d, p_hit.shape))

    # Precompute static surface noise & weathering masks at hit points
    px, py, pz = p_hit[..., 0], p_hit[..., 1], p_hit[..., 2]
    grain = fbm_2d(px * 4.5 + py * 2.1, pz * 4.5, octaves=3)
    fine = value_noise_2d(px * 19.0 + py * 11.0, pz * 19.0)
    moss_noise = fbm_2d(px * 2.4 - 3.1, pz * 2.4 + 1.7, octaves=3)
    streak = value_noise_2d(px * 14.0 + pz * 14.0, py * 0.65)
    sky_base = renderer._sky_color(rd)

    # Precompute Act I pristine albedos
    alb_pristine = np.zeros_like(p_hit)
    terr_col = np.stack([0.22 + 0.08 * grain, 0.21 + 0.07 * grain, 0.23 + 0.06 * grain], axis=-1)
    stone_col = np.stack([0.44 + 0.10 * grain - 0.05 * fine, 0.41 + 0.09 * grain - 0.05 * fine, 0.38 + 0.08 * grain - 0.04 * fine], axis=-1)
    plaster_col = np.stack([0.78 - 0.06 * fine, 0.74 - 0.06 * fine, 0.67 - 0.05 * fine], axis=-1)
    copper_col = np.stack([0.48 + 0.08 * grain, 0.29 + 0.05 * grain, 0.20 + 0.03 * grain], axis=-1)
    is_beacon = mat_hit == renderer.MAT_BEACON
    alb_pristine = np.where((mat_hit == renderer.MAT_TERRAIN)[..., None], terr_col, alb_pristine)
    alb_pristine = np.where((mat_hit == renderer.MAT_STONE)[..., None], stone_col, alb_pristine)
    alb_pristine = np.where((mat_hit == renderer.MAT_PLASTER)[..., None], plaster_col, alb_pristine)
    alb_pristine = np.where((mat_hit == renderer.MAT_COPPER)[..., None], copper_col, alb_pristine)
    alb_pristine = np.where(is_beacon[..., None], np.array([1.0, 0.85, 0.55], dtype=np.float32), alb_pristine)

    sh_dir = np.array(genome.sun_history_dir, dtype=np.float32)
    sh_dir /= np.linalg.norm(sh_dir)
    sun_exp = np.clip(np.sum(n_hit * sh_dir, axis=-1), 0.0, 1.0)
    crevice = 1.0 - ao_hit
    upward = np.clip(n_hit[..., 1], 0.0, 1.0)
    wall_mask = np.clip(1.0 - np.abs(n_hit[..., 1]), 0.0, 1.0)

    beacon_pos = np.array([1.85, 4.65, 5.2], dtype=np.float32)
    to_b_hit = beacon_pos - p_hit
    dist_b2_hit = np.sum(to_b_hit * to_b_hit, axis=-1) + 0.35
    ndotb_hit = np.clip(np.sum(n_hit * (to_b_hit / np.sqrt(dist_b2_hit)[..., None]), axis=-1), 0.0, 1.0)
    ndotl_hit = np.clip(np.sum(n_hit * sun_d, axis=-1), 0.0, 1.0)
    ndotv_hit = np.clip(np.sum(n_hit * (-rd_hit), axis=-1), 0.0, 1.0)
    fresnel_hit = (1.0 - ndotv_hit) ** 3.0
    h_vec = sun_d - rd_hit
    h_vec /= np.maximum(np.linalg.norm(h_vec, axis=-1, keepdims=True), 1e-6)
    ndoth_hit = np.clip(np.sum(n_hit * h_vec, axis=-1), 0.0, 1.0)

    scol = np.array(genome.sun_color, dtype=np.float32)
    zen = np.array(genome.sky_zenith, dtype=np.float32)
    hor = np.array(genome.sky_horizon, dtype=np.float32)
    sky_fill_hit = (zen * 0.65 + hor * 0.35) * (0.4 + 0.6 * upward)[..., None]

    # Pre-cache sun god-ray factor and water intersection vectors
    sun_align = np.clip(np.sum(rd * sun_d, axis=-1), 0.0, 1.0)
    god_rays_base = (sun_align ** 7.0) * np.where(hit, 0.25, 1.0) * genome.god_ray_strength
    yn_vig = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None]
    xn_vig = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :]
    vig = np.clip(1.0 - 0.28 * (xn_vig * xn_vig + yn_vig * yn_vig), 0.5, 1.0)[..., None]

    def _frame_gen():
        for f_idx in range(num_frames):
            ut = f_idx / max(1, num_frames - 1)
            # Temporal timeline:
            #   0.00 -> 0.45: Year 0 -> Year 90 (moss, bleaching, rust, patina)
            #   0.28 -> 0.78: Monsoon flood rises from -1.25 -> -0.12 + wetness + ripples
            #   0.42 -> 1.00: Storm dusk deepens + beacon ignites + searchlight pans 360/arc
            age_f = min(1.0, ut / 0.45)
            flood_s = max(0.0, min(1.0, (ut - 0.25) / 0.52))
            flood_ease = flood_s * flood_s * (3.0 - 2.0 * flood_s)
            wl = -1.25 + 1.13 * flood_ease
            wet = min(1.0, max(0.0, (ut - 0.22) / 0.35)) * genome.wetness
            beacon_s = min(1.0, max(0.0, (ut - 0.38) / 0.24))
            beacon_power = 0.25 + 4.35 * beacon_s
            darkroom_s = min(1.0, max(0.0, (ut - 0.42) / 0.30))

            # Dynamic Act II surface weathering
            alb = alb_pristine.copy()
            if age_f > 0.01:
                alb = alb + genome.bleach_strength * age_f * sun_exp[..., None] * np.array([0.14, 0.11, 0.06], dtype=np.float32)
                moss_m = np.clip((crevice * 0.75 + upward * 0.45) * moss_noise * 1.65 * genome.moss_intensity * age_f, 0.0, 0.92)
                moss_m = np.where(is_beacon, 0.0, moss_m)
                alb = alb * (1.0 - moss_m[..., None]) + np.array([0.09, 0.23, 0.11], dtype=np.float32) * moss_m[..., None]
                drip_m = _smoothstep(0.45, 0.85, streak) * wall_mask * genome.rust_drip_intensity * age_f * 0.65
                drip_m = np.where(is_beacon, 0.0, drip_m)
                alb = alb * (1.0 - drip_m[..., None]) + np.array([0.18, 0.13, 0.09], dtype=np.float32) * drip_m[..., None]
                pat_m = np.where(mat_hit == renderer.MAT_COPPER, _smoothstep(0.3, 0.8, grain) * 0.8 * age_f, 0.0)
                alb = alb * (1.0 - pat_m[..., None]) + np.array([0.20, 0.52, 0.44], dtype=np.float32) * pat_m[..., None]

            # Dynamic Act III surface wetness
            rough = np.where(mat_hit == renderer.MAT_COPPER, 0.35, 0.75).astype(np.float32)
            if wet > 0.01:
                near_w = 1.0 - _smoothstep(wl - 0.1, wl + 0.65, py)
                wet_m = np.clip(np.maximum(near_w, np.clip(n_hit[..., 1] * 0.5 + 0.5, 0.0, 1.0) * 0.72) * wet, 0.0, 1.0)
                wet_m = np.where(is_beacon, 0.0, wet_m)
                alb = alb * (1.0 - 0.48 * wet_m[..., None])
                rough = rough * (1.0 - 0.75 * wet_m) + 0.08 * wet_m

            alb = np.clip(alb, 0.0, 1.0)
            rough = np.clip(rough, 0.05, 1.0)
            emis = np.where(is_beacon[..., None], np.array([1.0, 0.72, 0.34], dtype=np.float32) * beacon_power, 0.0)

            shin = np.clip(2.0 / (rough ** 4) - 2.0, 2.0, 180.0)
            spec = (ndoth_hit ** shin) * (1.0 - rough) * 0.65
            sun_lit = scol * ((ndotl_hit * sun_shad)[..., None] * alb + (spec * sun_shad)[..., None] * 0.45)
            amb_lit = alb * sky_fill_hit * (0.25 + 0.75 * ao_hit[..., None]) * 1.15
            # Wet dielectric sheen on rain-soaked surfaces
            wet_gain = (0.35 + 0.65 * (1.0 - rough)) * wet
            sheen = (zen * 0.55 + hor * 0.45) * fresnel_hit[..., None] * wet_gain[..., None] * 0.85 * ao_hit[..., None]
            amb_lit = amb_lit + sheen
            b_lit = np.array([1.0, 0.72, 0.34], dtype=np.float32) * (0.4 + 8.1 * beacon_s) * ((ndotb_hit / dist_b2_hit)[..., None] * alb)

            # Sky transitions slightly cooler/duskier as storm approaches
            col = sky_base * (1.0 - 0.18 * darkroom_s)
            col[hit] = sun_lit + amb_lit + b_lit + emis
            solid_t = solid_t_base.copy()

            # Dynamic Flood Water Plane + Expanding Raindrop Ripples + Shoreline Foam
            denom = rd[..., 1]
            w_hit = (denom < -1e-4) & (ro_val[1] > wl)
            t_w = np.where(w_hit, (wl - ro_val[1]) / np.where(w_hit, denom, -1.0), max_dist)
            w_vis = w_hit & (t_w > 0.05) & (t_w < solid_t)
            if np.any(w_vis):
                pw = ro_val + t_w[w_vis, None] * rd[w_vis]
                wx, wz = pw[..., 0], pw[..., 2]
                dx_n = np.zeros_like(wx)
                dz_n = np.zeros_like(wz)
                for rcx, rcz in genome.ripple_centers:
                    rx, rz = wx - rcx, wz - rcz
                    rdist = np.sqrt(rx * rx + rz * rz) + 1e-4
                    amp = np.exp(-rdist * 0.75) * 0.034
                    wave = np.cos(rdist * 24.0 - ut * 28.0) * amp
                    dx_n += wave * (rx / rdist)
                    dz_n += wave * (rz / rdist)
                wind_n = fbm_2d(wx * 3.8 + ut * 1.2, wz * 5.2 - ut * 0.9, octaves=2) - 0.5
                dx_n += wind_n * 0.045
                dz_n += wind_n * 0.035
                nw = np.stack([-dx_n, np.ones_like(dx_n), -dz_n], axis=-1)
                nw /= np.linalg.norm(nw, axis=-1, keepdims=True)
                rd_w = rd[w_vis]
                refl_rd = rd_w - 2.0 * np.sum(rd_w * nw, axis=-1, keepdims=True) * nw
                refl_rd[..., 1] = np.abs(refl_rd[..., 1])
                refl_col = renderer._sky_color(refl_rd) * (1.0 - 0.18 * darkroom_s)

                to_b_w = beacon_pos - pw
                to_b_w /= np.maximum(np.linalg.norm(to_b_w, axis=-1, keepdims=True), 1e-5)
                b_refl = np.clip(np.sum(refl_rd * to_b_w, axis=-1), 0.0, 1.0)
                refl_col += np.array([1.0, 0.68, 0.30], dtype=np.float32) * ((b_refl ** 36) * 3.8 * beacon_s + (b_refl ** 8) * 0.45 * beacon_s)[..., None]

                cos_th = np.clip(np.sum(-rd_w * nw, axis=-1), 0.0, 1.0)
                fresnel = 0.04 + 0.96 * ((1.0 - cos_th) ** 4.0)
                w_depth = np.clip(solid_t[w_vis] - t_w[w_vis], 0.0, 4.0)
                trans = np.exp(-w_depth * 0.85)
                under = col[w_vis] * trans[..., None] + np.array([0.02, 0.06, 0.09], dtype=np.float32) * (1.0 - trans[..., None])
                w_col = under * (1.0 - fresnel[..., None]) + refl_col * fresnel[..., None]
                foam_n = fbm_2d(wx * 4.6 + ut * 0.8, wz * 4.6 - 0.7, octaves=2)
                foam_b = (1.0 - _smoothstep(0.01, 0.22, w_depth)) * _smoothstep(0.35, 0.76, foam_n) * flood_s
                col[w_vis] = w_col * (1.0 - foam_b[..., None] * 0.65) + np.array([0.78, 0.82, 0.86], dtype=np.float32) * (foam_b[..., None] * 0.65)
                solid_t[w_vis] = t_w[w_vis]

            # Dynamic Valley Mist
            if flood_s > 0.01:
                sky_damp = np.where(hit | w_vis, 1.0, 0.25)
                fog_amt = (1.0 - np.exp(-solid_t * (genome.fog_density * flood_s))) * sky_damp
                col = col * (1.0 - fog_amt[..., None]) + np.array(genome.fog_color, dtype=np.float32) * fog_amt[..., None]

            # Dynamic Act IV: God Rays + Rotating Volumetric Searchlight + Drifting Fireflies
            if darkroom_s > 0.01:
                col += scol * god_rays_base[..., None] * 0.42 * darkroom_s
                # Pan searchlight sweep across the cove
                sweep_ang = -2.35 + math.sin(ut * math.tau * 1.1) * 0.85
                beam_dir = np.array([math.cos(sweep_ang), -0.18, math.sin(sweep_ang)], dtype=np.float32)
                beam_dir /= np.linalg.norm(beam_dir)
                beam_acc = np.zeros((gh, gw), dtype=np.float32)
                for ts in np.linspace(2.4, 13.2, 14, dtype=np.float32):
                    act_s = ts < solid_t
                    if not np.any(act_s):
                        continue
                    sp = ro_val + ts * rd
                    rel = sp - beacon_pos
                    db = np.linalg.norm(rel, axis=-1) + 1e-4
                    cone = np.clip(np.sum((rel / db[..., None]) * beam_dir, axis=-1), 0.0, 1.0) ** 14.0
                    atten = np.exp(-db * 0.14) * (db > 0.35)
                    beam_acc += np.where(act_s, cone * atten, 0.0)
                col += np.array([1.0, 0.80, 0.42], dtype=np.float32) * (beam_acc / 14.0)[..., None] * 6.0 * darkroom_s

                for pidx, part in enumerate(genome.particles):
                    p0 = np.array(part["pos"], dtype=np.float32)
                    ppos = p0 + np.array([0.16 * math.sin(ut * math.tau + pidx), 0.28 * ut, 0.10 * math.cos(ut * math.tau + pidx)], dtype=np.float32)
                    prad = float(part["r"])
                    pcol = np.array(part["color"], dtype=np.float32)
                    to_p = ppos - ro_val
                    if float(np.dot(to_p, fwd)) <= 0.3:
                        continue
                    t_ray = np.sum(rd * to_p, axis=-1)
                    dist2 = np.sum((ro_val + t_ray[..., None] * rd - ppos) ** 2, axis=-1)
                    vis = (t_ray > 0.2) & (t_ray < solid_t)
                    glow = (np.exp(-dist2 / (prad * prad * 2.5)) * 1.45 + np.exp(-dist2 / (prad * prad * 22.0)) * 0.22) * darkroom_s
                    col += np.where(vis[..., None], pcol * glow[..., None], 0.0)

                bright = np.maximum(col - 0.85, 0.0)
                if np.any(bright > 0.01):
                    col += cv2.GaussianBlur(bright, (0, 0), sigmaX=12.0) * (0.48 * genome.bloom_strength * darkroom_s)

            # ACES Tone Mapping + Ken Burns gentle push-in crop (768x432 -> 720x404)
            col = col * genome.exposure
            col = np.clip((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0)
            col = np.power(col, 1.0 / 2.2)
            col = np.clip((col - 0.5) * (1.0 + 0.10 * darkroom_s) + 0.5, 0.0, 1.0)
            col = col * (1.0 - (1.0 - vig) * darkroom_s)
            img_u8 = np.clip(col * 255.0, 0.0, 255.0).astype(np.uint8)

            zoom = 1.0 - 0.062 * ut
            cw = int(round(gw * zoom))
            ch = int(round(gh * zoom))
            x0 = (gw - cw) // 2
            y0 = (gh - ch) // 2
            cropped = img_u8[y0 : y0 + ch, x0 : x0 + cw]
            yield cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)

    return write_mp4(_frame_gen(), out_path, fps=fps)


def render_pareidolia_bezier_video_and_svg(
    mp4_path: Path,
    anim_svg_path: Path,
    genome: PareidoliaGenome | None = None,
    width: int = 640,
    height: int = 426,
    fps: int = 24,
) -> tuple[Path, Path]:
    """Synthesize a Bézier Chaos-to-Order film + Kinetic Motion MP4 + Animated SVG."""
    genome = genome or default_torii_pareidolia_genome()
    # Lean fast curve count for crisp real-time video trajectory
    vid_genome = PareidoliaGenome(
        title=genome.title,
        sky_top=genome.sky_top,
        sky_horizon=genome.sky_horizon,
        ground_color=genome.ground_color,
        horizon_y=genome.horizon_y,
        light_dir_2d=genome.light_dir_2d,
        num_strokes=116,
        residual_strokes=34,
        saboteur_chaos=genome.saboteur_chaos,
        subjects=genome.subjects,
    )
    painter = SensoryCourtPainter(vid_genome, seed=42)
    train_h, train_w = 96, 144
    target, saliency = painter._build_pareidolia_target(train_h, train_w)
    bg = torch.tensor(vid_genome.sky_top, dtype=torch.float32) * 0.65

    n0 = vid_genome.num_strokes
    b1 = min(n0, max(1, int(n0 * 0.28)))
    b2 = min(n0, max(b1, int(n0 * 0.72)))

    params = {
        "p0": torch.nn.Parameter(torch.randn(n0, 2) * 1.15),
        "delta": torch.nn.Parameter(torch.randn(n0, 2) * 1.1),
        "bend": torch.nn.Parameter(torch.randn(n0, 2) * 1.0),
        "w_end": torch.nn.Parameter(torch.randn(n0) * 0.9 - 0.5),
        "w_mid": torch.nn.Parameter(torch.randn(n0) * 0.9 - 0.2),
        "rgb": torch.nn.Parameter(torch.randn(n0, 3) * 1.3),
        "alpha": torch.nn.Parameter(torch.randn(n0) * 0.6 - 0.2),
    }
    opt = torch.optim.Adam(list(params.values()), lr=0.095)
    steps = 72
    spawn_step = 36
    snapshots: list[dict[str, torch.Tensor]] = []

    def _snap(p_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in p_dict.items()}

    for step in range(steps):
        opt.zero_grad()
        img = painter.render_bezier_curves(params, train_h, train_w, bg, b1, b2, chunk_size=32)
        err_spatial = torch.mean((img - target) ** 2, dim=-1) * saliency
        l_par = torch.mean(err_spatial)
        lum_p = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
        lum_t = target[..., 0] * 0.299 + target[..., 1] * 0.587 + target[..., 2] * 0.114
        l_chi = F.mse_loss(lum_p[:, 1:] - lum_p[:, :-1], lum_t[:, 1:] - lum_t[:, :-1]) + F.mse_loss(lum_p[1:, :] - lum_p[:-1, :], lum_t[1:, :] - lum_t[:-1, :])
        l_pen = torch.mean(torch.sigmoid(params["w_mid"][b1:]) ** 2) * 0.008
        loss = l_par + 3.2 * l_chi + l_pen
        loss.backward()
        opt.step()

        if step % 2 == 0 or step == steps - 1:
            snapshots.append(_snap(params))

        if step == spawn_step:
            with torch.no_grad():
                params = painter._spawn_residual_curves(params, err_spatial.detach(), target, vid_genome.residual_strokes)
                snapshots.append(_snap(params))
            opt = torch.optim.Adam(list(params.values()), lr=0.062)

    # Export kinetic native Animated SVG with SMIL animations for pine sway & boat drift
    with torch.no_grad():
        p0_d, p1_d, p2_d, w_end_d, w_mid_d, rgb_d, alp_d = painter._decode_curves(params, b1, b2)

    def _hex(c: torch.Tensor) -> str:
        r, g, b = (int(np.clip(float(v) * 255.0, 0, 255)) for v in c)
        return f"#{r:02x}{g:02x}{b:02x}"

    svg_w, svg_h = 1200, 800
    scale_ref = min(svg_w, svg_h)
    sky_top_hex = _hex(torch.tensor(vid_genome.sky_top) * 0.65)
    sky_hor_hex = _hex(torch.tensor(vid_genome.sky_horizon))
    gnd_hex = _hex(torch.tensor(vid_genome.ground_color))
    hy_pct = int(round(vid_genome.horizon_y * 100))

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}">',
        f'  <title>{escape(vid_genome.title)} (Animated)</title>',
        "  <defs>",
        '    <linearGradient id="backdrop" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{sky_top_hex}"/>',
        f'      <stop offset="{hy_pct}%" stop-color="{sky_hor_hex}" stop-opacity="0.55"/>',
        f'      <stop offset="100%" stop-color="{gnd_hex}"/>',
        "    </linearGradient>",
        '    <filter id="mistBlur" x="-15%" y="-15%" width="130%" height="130%">',
        '      <feGaussianBlur stdDeviation="12"/>',
        "    </filter>",
        "  </defs>",
        f'  <rect width="{svg_w}" height="{svg_h}" fill="url(#backdrop)"/>',
    ]

    # Classify curves into animated semantic groups by spatial anchor
    boat_paths, branch_paths, water_paths, static_paths, wash_paths = [], [], [], [], []
    n_tot = p0_d.shape[0]
    for i in range(n_tot):
        x0, y0 = float(p0_d[i, 0]) * svg_w, float(p0_d[i, 1]) * svg_h
        x1, y1 = float(p1_d[i, 0]) * svg_w, float(p1_d[i, 1]) * svg_h
        x2, y2 = float(p2_d[i, 0]) * svg_w, float(p2_d[i, 1]) * svg_h
        sw = max(1.2, float(0.65 * w_mid_d[i] + 0.35 * w_end_d[i]) * scale_ref * 1.6)
        col_hex = _hex(rgb_d[i])
        op = min(0.95, float(alp_d[i]) * (0.55 if i < b1 else 0.90))
        path_el = (
            f'    <path d="M {x0:.1f},{y0:.1f} Q {x1:.1f},{y1:.1f} {x2:.1f},{y2:.1f}" '
            f'fill="none" stroke="{col_hex}" stroke-width="{sw:.1f}" '
            f'stroke-linecap="round" stroke-opacity="{op:.2f}"/>'
        )
        cx_n, cy_n = float(p0_d[i, 0]), float(p0_d[i, 1])
        if i < b1:
            wash_paths.append(path_el)
        elif cx_n < 0.35 and 0.65 <= cy_n <= 0.78:
            boat_paths.append(path_el)
        elif cx_n > 0.70 and cy_n < 0.30:
            branch_paths.append(path_el)
        elif cy_n > 0.63:
            water_paths.append(path_el)
        else:
            static_paths.append(path_el)

    svg_lines.append('  <g id="washes" filter="url(#mistBlur)">')
    svg_lines.extend(wash_paths)
    svg_lines.append("  </g>")
    svg_lines.append('  <g id="water-ripples">')
    svg_lines.append('    <animateTransform attributeName="transform" type="translate" values="-6,0; 6,0; -6,0" dur="5s" repeatCount="indefinite"/>')
    svg_lines.extend(water_paths)
    svg_lines.append("  </g>")
    svg_lines.append('  <g id="torii-and-sky">')
    svg_lines.extend(static_paths)
    svg_lines.append("  </g>")
    svg_lines.append('  <g id="lantern-boat">')
    svg_lines.append('    <animateTransform attributeName="transform" type="translate" values="0,0; 28,-3; 0,0" dur="7s" repeatCount="indefinite"/>')
    svg_lines.extend(boat_paths)
    svg_lines.append("  </g>")
    svg_lines.append('  <g id="pine-branch">')
    svg_lines.append('    <animateTransform attributeName="transform" type="rotate" values="-1.2 1150 90; 1.4 1150 90; -1.2 1150 90" dur="4.5s" repeatCount="indefinite"/>')
    svg_lines.extend(branch_paths)
    svg_lines.append("  </g>")
    svg_lines.append("</svg>")

    anim_svg_path.parent.mkdir(parents=True, exist_ok=True)
    anim_svg_path.write_text("\n".join(svg_lines), encoding="utf-8")

    # Build MP4 frames:
    # Part A: Chaos -> Bézier Convergence + Residual Spawn (interpolated snapshots)
    # Part B: Kinetic Motion DSL on converged Bézier curves (boat drift, branch sway, water shimmer)
    final_snap = snapshots[-1]
    is_boat = (p0_d[:, 0] < 0.35) & (p0_d[:, 1] >= 0.65) & (p0_d[:, 1] <= 0.78)
    is_branch = (p0_d[:, 0] > 0.70) & (p0_d[:, 1] < 0.30)
    is_water = (p0_d[:, 1] > 0.63) & (~is_boat)

    def _frame_gen():
        with torch.no_grad():
            # Part A: 100 interpolated optimization frames
            for idx in range(len(snapshots) - 1):
                s_a, s_b = snapshots[idx], snapshots[idx + 1]
                # Skip interpolation across the jump where residual curves appear
                if s_a["p0"].shape[0] != s_b["p0"].shape[0]:
                    sub_steps = [0.0]
                else:
                    sub_steps = [0.0, 0.5]
                for alpha_t in sub_steps:
                    if alpha_t == 0.0:
                        interp = s_a
                    else:
                        interp = {k: s_a[k] * (1.0 - alpha_t) + s_b[k] * alpha_t for k in s_a}
                    img_t = painter.render_bezier_curves(interp, height, width, bg, b1, b2, chunk_size=32)
                    yield np.clip(img_t.numpy() * 255.0, 0, 255).astype(np.uint8)

            # Part B: 54 frames (2.25s) of Zero-Training Kinetic Motion DSL!
            for k in range(54):
                ut = k / 54.0
                ph = ut * math.tau
                moved = {key: val.clone() for key, val in final_snap.items()}
                # Shift boat horizontally & bob vertically in logit space (small smooth delta)
                boat_dx = 0.12 * math.sin(ph)
                boat_dy = 0.025 * math.sin(ph * 2.0)
                moved["p0"][is_boat, 0] += boat_dx
                moved["p0"][is_boat, 1] += boat_dy
                # Pine branch twilight breeze sway
                moved["bend"][is_branch, 1] += 0.22 * math.sin(ph * 1.5)
                moved["delta"][is_branch, 1] += 0.14 * math.sin(ph * 1.5)
                # Shimmering water reflections
                moved["p0"][is_water, 0] += 0.035 * torch.sin(ph * 2.0 + p0_d[is_water, 1] * 30.0)
                img_t = painter.render_bezier_curves(moved, height, width, bg, b1, b2, chunk_size=32)
                yield np.clip(img_t.numpy() * 255.0, 0, 255).astype(np.uint8)

    write_mp4(_frame_gen(), mp4_path, fps=fps)
    return mp4_path, anim_svg_path
