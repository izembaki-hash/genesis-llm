"""1D-to-2D Physical Emergence & Frequency-Domain Engines.

Paradigms implemented:
1. Morphogenetic DNA (Gray-Scott Reaction-Diffusion shaded with 3D relief lighting).
2. 1D Falling-Sand Nozzle Symphony (temporal 1D nozzle stream -> 2D geological strata).
3. Frequency-Domain / Fourier Harmonic Wave Painting (coarse-to-fine global waves).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from genesis_llm.utils import load_ui_font


def _laplacian_periodic(grid: np.ndarray) -> np.ndarray:
    """9-point isotropic discrete Laplacian with periodic boundaries."""
    return (
        -1.0 * grid
        + 0.2 * (
            np.roll(grid, 1, axis=0)
            + np.roll(grid, -1, axis=0)
            + np.roll(grid, 1, axis=1)
            + np.roll(grid, -1, axis=1)
        )
        + 0.05 * (
            np.roll(np.roll(grid, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(grid, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(grid, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(grid, -1, axis=0), -1, axis=1)
        )
    )


@dataclass
class MorphogenDNA:
    """Spatial chemical DNA blueprint authored by an LLM."""

    title: str = "Bioluminescent Coral Galaxy"
    size: int = 420
    steps: int = 2200
    feed_center: float = 0.032
    feed_edge: float = 0.047
    kill_center: float = 0.057
    kill_edge: float = 0.0605
    seed_points: list[tuple[float, float, float]] = field(
        default_factory=lambda: [
            (0.50, 0.50, 0.045),
            (0.28, 0.34, 0.030),
            (0.72, 0.32, 0.030),
            (0.24, 0.68, 0.030),
            (0.74, 0.70, 0.030),
            (0.50, 0.18, 0.025),
            (0.50, 0.82, 0.025),
            (0.16, 0.50, 0.025),
            (0.84, 0.50, 0.025),
        ]
    )


def render_morphogenesis(dna: MorphogenDNA, out_size: int = 768) -> Image.Image:
    """Grow a biological pattern from pure Gray-Scott chemical equations and shade in 3D."""
    n = dna.size
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    dx = x - 0.5
    dy = y - 0.5
    r = np.sqrt(dx * dx + dy * dy)
    angle = np.arctan2(dy, dx)

    # Spatial modulation of reaction rates (spiral coral gradient)
    spiral = 0.5 + 0.5 * np.sin(r * 18.0 - angle * 3.0)
    t_rad = np.clip(r * 1.45, 0.0, 1.0)
    feed = dna.feed_center * (1.0 - t_rad) + dna.feed_edge * t_rad + (spiral - 0.5) * 0.005
    kill = dna.kill_center * (1.0 - t_rad) + dna.kill_edge * t_rad - (spiral - 0.5) * 0.0018

    u = np.ones((n, n), dtype=np.float32)
    v = np.zeros((n, n), dtype=np.float32)

    rng = np.random.default_rng(42)
    for sx, sy, sr in dna.seed_points:
        dist = np.sqrt((x - sx) ** 2 + (y - sy) ** 2)
        mask = dist < sr
        u[mask] = 0.50
        v[mask] = 0.25 + rng.uniform(0.0, 0.08, size=np.count_nonzero(mask)).astype(np.float32)

    # Multi-ring & phyllotaxis spiral seeds so the entire ecosystem blooms richly
    for ring_r in (0.17, 0.30, 0.42):
        ring = (np.abs(r - ring_r) < 0.009) & (np.sin(angle * 7.0 + ring_r * 12.0) > -0.25)
        u[ring] = 0.50
        v[ring] = 0.25 + rng.uniform(0.0, 0.06, size=np.count_nonzero(ring)).astype(np.float32)

    du, dv = 0.16, 0.08
    dt = 1.0
    for _ in range(dna.steps):
        lu = _laplacian_periodic(u)
        lv = _laplacian_periodic(v)
        uvv = u * v * v
        u += (du * lu - uvv + feed * (1.0 - u)) * dt
        v += (dv * lv + uvv - (feed + kill) * v) * dt

    # Compute 3D surface normals from morphogen heightfield for specular relief
    height = cv2.GaussianBlur(v, (0, 0), sigmaX=1.1)
    gy, gx = np.gradient(height * 26.0)
    normals = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)

    light_dir = np.array([-0.62, -0.52, 0.585], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_vec = light_dir + view_dir
    half_vec /= np.linalg.norm(half_vec)

    ndotl = np.clip(np.sum(normals * light_dir, axis=-1), 0.0, 1.0)
    spec = np.clip(np.sum(normals * half_vec, axis=-1), 0.0, 1.0) ** 42.0

    # Deep abyssal navy -> teal -> coral amber -> bioluminescent gold palette
    v_norm = np.clip((height - height.min()) / max(1e-6, height.max() - height.min()), 0.0, 1.0)
    v_vis = np.power(v_norm, 0.82)
    abyss = np.array([0.025, 0.055, 0.125], dtype=np.float32)
    teal = np.array([0.06, 0.40, 0.50], dtype=np.float32)
    coral = np.array([0.95, 0.38, 0.24], dtype=np.float32)
    gold = np.array([1.00, 0.90, 0.62], dtype=np.float32)

    t1 = np.clip(v_vis * 2.2, 0.0, 1.0)[..., None]
    c1 = abyss * (1.0 - t1) + teal * t1
    t2 = np.clip((v_vis - 0.32) / 0.42, 0.0, 1.0)[..., None]
    c2 = c1 * (1.0 - t2) + coral * t2
    t3 = np.clip((v_vis - 0.70) / 0.30, 0.0, 1.0)[..., None]
    base_col = c2 * (1.0 - t3) + gold * t3

    # Ambient occlusion from local height (creases stay deep, ridges catch light)
    local_mean = cv2.GaussianBlur(height, (0, 0), sigmaX=9.0)
    crevice = np.clip((height - local_mean) * 22.0, 0.0, 1.0)
    lit = base_col * (0.33 + 0.84 * ndotl[..., None]) * (0.86 + 0.14 * crevice[..., None])
    lit = lit + np.array([1.0, 0.93, 0.80], dtype=np.float32) * spec[..., None] * 0.55
    # Bioluminescent bloom around the brightest ridges
    hot = np.clip((v_norm - 0.55) / 0.45, 0.0, 1.0) ** 2
    bloom = cv2.GaussianBlur(hot.astype(np.float32), (0, 0), sigmaX=max(2.0, n / 90.0))
    lit = lit + bloom[..., None] * np.array([0.95, 0.42, 0.18], dtype=np.float32) * 0.32
    # Gentle background vignette to focus the specimen
    vignette = np.clip(1.0 - 0.22 * (r * r), 0.62, 1.0)
    lit = np.clip(lit, 0.0, 1.0) * vignette[..., None]

    img_small = (np.clip(lit, 0.0, 1.0) * 255.0).astype(np.uint8)
    img_big = cv2.resize(img_small, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(img_big, mode="RGB")


@dataclass
class SandNozzleCommand:
    """Single 1D time-step command controlling a falling-sand nozzle."""

    t_start: float
    t_end: float
    x_fn: str  # sinusoidal, sweep, pulse
    x_center: float
    x_amp: float
    freq: float
    radius: int
    color: tuple[int, int, int]
    density_rate: float = 1.0


def _make_twilight_sky(ow: int, oh: int, seed: int = 7) -> np.ndarray:
    """Render an anti-aliased twilight sky with crescent moon and sub-pixel stars at output resolution."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, oh, dtype=np.float32)[:, None, None]
    top = np.array([10, 14, 40], dtype=np.float32)
    mid = np.array([92, 56, 96], dtype=np.float32)
    bot = np.array([238, 134, 76], dtype=np.float32)
    t1 = np.clip(y / 0.55, 0.0, 1.0)
    t2 = np.clip((y - 0.55) / 0.45, 0.0, 1.0)
    sky = (top * (1.0 - t1) + mid * t1) * (1.0 - t2) + bot * t2
    sky = np.broadcast_to(sky, (oh, ow, 3)).astype(np.float32).copy()

    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    mx, my = 0.76 * ow, 0.215 * oh
    mr, br = 0.064 * oh, 0.0565 * oh
    d1 = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
    d2 = np.sqrt((xx - (mx + 0.018 * ow)) ** 2 + (yy - (my - 0.015 * oh)) ** 2)
    glow = np.exp(-d1 / (0.085 * oh)) * 0.42 + np.exp(-d1 / (0.030 * oh)) * 0.22
    sky += glow[..., None] * np.array([150, 116, 86], dtype=np.float32)
    aa = 1.4
    disc = np.clip((mr - d1) / aa + 0.5, 0.0, 1.0)
    bite = np.clip((d2 - br) / aa + 0.5, 0.0, 1.0)
    crescent = (disc * bite)[..., None]
    sky = sky * (1.0 - crescent) + np.array([255, 246, 220], dtype=np.float32) * crescent

    img = np.clip(sky, 0.0, 255.0).astype(np.uint8)
    n_stars = max(14, int(ow * oh * 0.00022))
    for _ in range(n_stars):
        sx = int(rng.integers(2, ow - 2))
        sy = int(rng.uniform(0.015, 0.5) * oh)
        if (sx - mx) ** 2 + (sy - my) ** 2 < (0.15 * oh) ** 2:
            continue
        b = int(rng.integers(150, 256))
        r = 1 if rng.random() < 0.82 else 2
        cv2.circle(img, (sx, sy), r, (b, b, min(255, b + 12)), -1, lineType=cv2.LINE_AA)
        if r == 2:
            cv2.circle(img, (sx, sy), 3, (b // 3, b // 3, b // 3), 1, lineType=cv2.LINE_AA)
    return img


def render_falling_sand(
    commands: list[SandNozzleCommand],
    width: int = 450,
    height: int = 300,
    total_steps: int = 680,
    out_size: tuple[int, int] = (900, 600),
) -> Image.Image:
    """Simulate a 1D temporal nozzle pouring colored sand under gravity & avalanches.

    Physics run on a compact simulation grid while sky, moon, stars and final
    compositing are rendered at the full output resolution for crisp, smooth dunes.
    """
    # Simulation grid stores RGB colors; occupied > 0
    sand = np.zeros((height, width, 3), dtype=np.uint8)
    occupied = np.zeros((height, width), dtype=bool)
    rng = np.random.default_rng(7)

    def _step_physics(passes: int = 2) -> None:
        for _ in range(passes):
            # Bottom-up vectorized sand settling (straight down, then diagonal slip)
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

                # Diagonal avalanche where straight down is blocked
                rem = occupied[r] & occupied[r + 1]
                if np.any(rem):
                    idx = np.flatnonzero(rem)
                    go_left_first = rng.random(len(idx)) < 0.5
                    for pos, left_first in zip(idx, go_left_first):
                        dirs = (-1, 1) if left_first else (1, -1)
                        for d in dirs:
                            nx = pos + d
                            if 0 <= nx < width and not occupied[r + 1, nx]:
                                occupied[r + 1, nx] = True
                                occupied[r, pos] = False
                                sand[r + 1, nx] = sand[r, pos]
                                sand[r, pos] = 0
                                break

    for step in range(total_steps):
        t = step / float(total_steps)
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
            py = 2
            for dx in range(-cmd.radius, cmd.radius + 1):
                nx = px + dx
                if 0 <= nx < width and not occupied[py, nx]:
                    if rng.random() < 0.72 * cmd.density_rate:
                        jitter = rng.integers(-10, 11, size=3)
                        col = np.clip(np.array(cmd.color, dtype=np.int32) + jitter, 0, 255).astype(np.uint8)
                        occupied[py, nx] = True
                        sand[py, nx] = col
        _step_physics(passes=2)

    # Final settling passes so all grains reach equilibrium
    _step_physics(passes=height)

    # Compute 2.5D dune ridge slope shading concentrated on the top sand crust
    top_row = np.argmax(occupied, axis=0).astype(np.float32)
    has_sand = np.any(occupied, axis=0)
    top_row = np.where(has_sand, top_row, float(height))
    slope_x = np.gradient(cv2.GaussianBlur(top_row[None, :], (5, 1), 1.2)[0])
    depth_below = np.maximum(np.arange(height, dtype=np.float32)[:, None] - top_row[None, :], 0.0)
    surface_weight = np.exp(-depth_below / 14.0)
    # Moon sits on upper right -> right-facing dune crests glow warm, leeward fall in shadow
    ridge_factor = np.clip(1.0 - slope_x[None, :] * 0.24, 0.58, 1.32)
    # Fine wind ripples crawling over the sunlit crust
    x_norm = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ripple = np.sin(x_norm * math.tau * 30.0 + top_row[None, :] * 0.10 + depth_below * 0.65)
    ripple_amt = 1.0 + 0.05 * ripple * surface_weight
    dune_shade = (1.0 + (ridge_factor - 1.0) * surface_weight) * ripple_amt
    lit_sand = np.clip(sand.astype(np.float32) * dune_shade[..., None], 0.0, 255.0)

    # Hi-res compositing: crisp anti-aliased sky + smoothly upscaled dust-free dunes
    ow, oh = out_size
    sky_hi = _make_twilight_sky(ow, oh).astype(np.float32)
    occ_f = occupied.astype(np.float32)
    num = cv2.resize(lit_sand * occ_f[..., None], (ow, oh), interpolation=cv2.INTER_CUBIC)
    den = cv2.resize(occ_f, (ow, oh), interpolation=cv2.INTER_CUBIC)
    alpha = np.clip(den, 0.0, 1.0)
    color = np.clip(num / np.maximum(den, 1e-4)[..., None], 0.0, 255.0)
    composed = sky_hi * (1.0 - alpha[..., None]) + color * alpha[..., None]
    return Image.fromarray(np.clip(composed, 0.0, 255.0).astype(np.uint8), mode="RGB")


def default_desert_sand_symphony() -> list[SandNozzleCommand]:
    """1D temporal nozzle sequence that builds layered Sahara dunes & oasis strata."""
    return [
        SandNozzleCommand(0.00, 0.28, "sinusoidal", 0.50, 0.45, 3.2, 7, (56, 32, 34), 1.0),
        SandNozzleCommand(0.18, 0.48, "sinusoidal", 0.48, 0.44, 2.0, 7, (124, 64, 44), 1.0),
        SandNozzleCommand(0.36, 0.66, "sweep", 0.50, 0.46, 1.0, 8, (186, 104, 52), 1.0),
        SandNozzleCommand(0.54, 0.80, "sinusoidal", 0.54, 0.40, 2.6, 6, (232, 154, 78), 1.0),
        SandNozzleCommand(0.72, 0.94, "sinusoidal", 0.26, 0.22, 1.6, 5, (246, 202, 124), 1.0),
        SandNozzleCommand(0.76, 0.94, "sinusoidal", 0.76, 0.20, 1.4, 5, (42, 112, 134), 1.0),
    ]


def _finish_fourier(canvas: np.ndarray) -> np.ndarray:
    """Tone-map a Fourier latent canvas to [0,1] with soft high-luminance bloom."""
    vis = np.clip(0.5 + 0.5 * np.tanh(canvas), 0.0, 1.0)
    bright = np.clip(vis - 0.70, 0.0, 1.0)
    if float(bright.max()) > 1e-4:
        sigma = max(1.2, canvas.shape[0] / 220.0)
        glow = cv2.GaussianBlur(bright.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
        vis = np.clip(vis + glow * 0.32, 0.0, 1.0)
    return vis


def render_fourier_wave_painting(
    harmonics: list[dict[str, Any]],
    size: int = 640,
) -> tuple[Image.Image, Image.Image]:
    """Generate an image purely by summing 2D Fourier spatial frequency waves.

    Returns (final_image, progressive_4panel_strip) showing low -> high frequencies.
    """
    y = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]

    canvas = np.zeros((size, size, 3), dtype=np.float32)
    stages: list[Image.Image] = []
    checkpoints = {
        max(1, len(harmonics) // 6),
        max(2, len(harmonics) // 3),
        max(3, (2 * len(harmonics)) // 3),
        len(harmonics),
    }

    for idx, h in enumerate(harmonics, start=1):
        kx = float(h["kx"])
        ky = float(h["ky"])
        phase = float(h.get("phase", 0.0))
        amp = np.array(h["amp"], dtype=np.float32)
        wave = np.cos(2.0 * math.pi * (kx * x + ky * y) + phase)
        canvas += wave[..., None] * amp
        if idx in checkpoints:
            vis = _finish_fourier(canvas)
            stages.append(Image.fromarray((vis * 255.0).astype(np.uint8), mode="RGB"))

    final = _finish_fourier(canvas)
    final_img = Image.fromarray((final * 255.0).astype(np.uint8), mode="RGB")

    # Build 4-step coarse-to-fine strip
    pw = 260
    font = load_ui_font(12)
    strip = Image.new("RGB", (pw * 4 + 25, pw + 32), (15, 17, 22))
    draw = ImageDraw.Draw(strip)
    for i, st in enumerate(stages[:4]):
        resized = st.resize((pw, pw), Image.Resampling.BICUBIC)
        px = 5 + i * (pw + 5)
        strip.paste(resized, (px, 26))
        draw.text((px + 6, 6), f"Waves 1..{sorted(checkpoints)[i]}", fill=(230, 225, 210), font=font)

    return final_img, strip
