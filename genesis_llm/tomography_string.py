"""Linguistic CT-Scan (Radon Tomography) & 256-Pin Physical String Art.

Instead of predicting 2D pixels, an LLM outputs 1D angular projections (sinograms)
or target density maps projected along rotating 1D rays, reconstructed via:
1. Filtered Back-Projection (Ramp-filtered Inverse Radon Transform) + SART refinement.
2. Greedy Radon String-Art Solver choosing a 1D pin sequence on a circular loom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from genesis_llm.utils import load_ui_font


def radon_transform(image: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """Compute discrete Radon transform (sinogram) of a square grayscale image."""
    n = image.shape[0]
    center = (n * 0.5, n * 0.5)
    sino = np.zeros((n, len(angles_deg)), dtype=np.float32)
    for i, ang in enumerate(angles_deg):
        rot_mat = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rotated = cv2.warpAffine(image, rot_mat, (n, n), flags=cv2.INTER_LINEAR)
        sino[:, i] = rotated.sum(axis=0)
    return sino


def inverse_radon_fbp(sinogram: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """Reconstruct a 2D image from 1D Radon slices via Ramp-Filtered Back-Projection."""
    n, num_angles = sinogram.shape
    # Ramp filter in frequency domain (Ram-Lak + cosine window)
    freqs = np.fft.rfftfreq(n).astype(np.float32)
    ramp = 2.0 * freqs * (0.54 + 0.46 * np.cos(math.pi * freqs / max(1e-6, freqs.max())))

    filtered = np.zeros_like(sinogram, dtype=np.float32)
    for i in range(num_angles):
        proj_fft = np.fft.rfft(sinogram[:, i])
        filtered[:, i] = np.fft.irfft(proj_fft * ramp, n=n)

    recon = np.zeros((n, n), dtype=np.float32)
    center = (n * 0.5, n * 0.5)
    for i, ang in enumerate(angles_deg):
        back = np.tile(filtered[:, i][None, :], (n, 1))
        rot_mat = cv2.getRotationMatrix2D(center, -float(ang), 1.0)
        recon += cv2.warpAffine(back, rot_mat, (n, n), flags=cv2.INTER_LINEAR)

    recon *= math.pi / (2.0 * max(1, num_angles))
    # Iterative non-negativity + consistency SART polish (4 fast passes)
    recon = np.maximum(recon, 0.0)
    for _ in range(4):
        sim_sino = radon_transform(recon, angles_deg)
        err = (sinogram - sim_sino) / float(n)
        corr = np.zeros_like(recon)
        for i, ang in enumerate(angles_deg):
            back = np.tile(err[:, i][None, :], (n, 1))
            rot_mat = cv2.getRotationMatrix2D(center, -float(ang), 1.0)
            corr += cv2.warpAffine(back, rot_mat, (n, n), flags=cv2.INTER_LINEAR)
        recon = np.maximum(recon + 0.35 * corr / max(1, num_angles), 0.0)
    return recon


def build_llm_sinogram_scene(size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a rich target scene & simulate LLM 1D angular projections across 90 angles.

    Returns (ground_truth_density, angles_deg, sinogram).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx - size * 0.5) / (size * 0.5)
    ny = (yy - size * 0.5) / (size * 0.5)
    r = np.sqrt(nx * nx + ny * ny)

    # Sculpt an expressive cybernetic/celestial owl-sphinx silhouette in density space
    density = np.zeros((size, size), dtype=np.float32)
    # Circular halo aura
    halo = np.exp(-((r - 0.72) ** 2) / 0.0025) * 0.65
    density += halo

    # Main head/body oval
    body = ((nx / 0.42) ** 2 + ((ny - 0.14) / 0.52) ** 2) < 1.0
    density[body] += 0.45

    # Feather/collar layered arcs
    for k in range(5):
        cy = 0.25 + k * 0.08
        arc = np.exp(-(((nx / 0.34) ** 2 + ((ny - cy) / 0.10) ** 2 - 1.0) ** 2) / 0.03)
        density += arc * 0.22 * (r < 0.75)

    # Iconic owl ear tufts (horn curves)
    left_ear = np.exp(-(((nx + 0.24 + (ny + 0.36) * 0.45) ** 2) / 0.006)) * (ny < -0.18) * (ny > -0.58)
    right_ear = np.exp(-(((nx - 0.24 - (ny + 0.36) * 0.45) ** 2) / 0.006)) * (ny < -0.18) * (ny > -0.58)
    density += (left_ear + right_ear) * 0.65

    # Facial disc rings & bright eyes (negative space with crisp pupils!)
    for sign in (-1.0, 1.0):
        ex = sign * 0.17
        ey = -0.18
        ed = np.sqrt((nx - ex) ** 2 + (ny - ey) ** 2)
        eye_socket = ed < 0.15
        density[eye_socket] *= 0.18
        iris_ring = np.exp(-((ed - 0.11) ** 2) / 0.0005) * 0.85
        pupil = (ed < 0.045).astype(np.float32) * 0.95
        density += iris_ring + pupil

    # Geometric beak
    beak = (np.abs(nx) < (0.07 * (1.0 - np.clip((ny + 0.12) / 0.22, 0.0, 1.0)))) & (ny > -0.12) & (ny < 0.10)
    density[beak] += 0.75

    # Mask smoothly inside circular loom
    density *= (r < 0.88).astype(np.float32)
    density = np.clip(density, 0.0, 1.2)

    angles = np.linspace(0.0, 180.0, 90, endpoint=False, dtype=np.float32)
    sino = radon_transform(density, angles)
    return density, angles, sino


@dataclass
class StringArtResult:
    """Output of the 256-pin String Art Radon weaver."""

    pin_sequence: list[int]
    thread_image: Image.Image
    comparison_panel: Image.Image


def weave_string_art(
    target_density: np.ndarray,
    num_pins: int = 280,
    num_strings: int = 2600,
    out_size: int = 840,
    dark_mode: bool = True,
) -> StringArtResult:
    """Weave a continuous 1D sequence of pins around a circle to form a 2D portrait."""
    n = target_density.shape[0]
    center = n * 0.5
    radius = n * 0.465

    # Compute circular pin coordinates
    angles = np.linspace(0.0, 2.0 * math.pi, num_pins, endpoint=False)
    pins_xy = [
        (
            int(round(center + radius * math.cos(a))),
            int(round(center + radius * math.sin(a))),
        )
        for a in angles
    ]

    # Precompute flat pixel indices along valid chords (skip very short chords)
    min_gap = max(14, num_pins // 14)
    chord_cache: dict[tuple[int, int], np.ndarray] = {}
    from_pins: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(num_pins)]
    for i in range(num_pins):
        x0, y0 = pins_xy[i]
        for j in range(i + min_gap, min(num_pins, i + num_pins - min_gap)):
            x1, y1 = pins_xy[j]
            steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
            xs = np.round(np.linspace(x0, x1, steps)).astype(np.int32)
            ys = np.round(np.linspace(y0, y1, steps)).astype(np.int32)
            valid = (xs >= 0) & (xs < n) & (ys >= 0) & (ys < n)
            flat = (ys[valid].astype(np.int32) * n + xs[valid].astype(np.int32)).astype(np.int32)
            chord_cache[(i, j)] = flat
            from_pins[i].append((j, flat))
            from_pins[j].append((i, flat))

    # Boost crisp structural edges AND create a negative-space penalty mask
    # so threads avoid crossing pitch-black voids unnecessarily.
    gx = cv2.Sobel(target_density, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(target_density, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx * gx + gy * gy)
    edge_mag = edge_mag / max(1e-6, edge_mag.max())
    norm_density = target_density.astype(np.float32) / max(1e-6, target_density.max())
    dark_void = np.clip(0.18 - norm_density, 0.0, 0.18) * 1.65
    residual = (np.clip(norm_density * 0.72 + edge_mag * 0.68, 0.0, 1.35) - dark_void).astype(np.float32)
    residual_flat = residual.reshape(-1).copy()

    # Greedy least-squares Radon line-integral solver with a decaying thread weight.
    # Selecting the chord that maximises  sum(residual) - 0.5*w*len  is the greedy
    # L2-optimal choice, and the decaying weight lets the loom spend its full budget
    # on progressively subtler structure instead of stalling at ~40%.
    curr_pin = 0
    pin_seq = [curr_pin]
    recent_list: list[int] = []
    recent_set: set[int] = set()
    max_recent = 18
    for step_idx in range(num_strings):
        progress = step_idx / max(1, num_strings - 1)
        thread_weight = 0.024 * (1.0 - 0.90 * progress)
        best_next = -1
        best_score = -1e18
        for nxt, flat in from_pins[curr_pin]:
            if nxt in recent_set or nxt == curr_pin:
                continue
            score = float(residual_flat[flat].sum()) - 0.5 * thread_weight * flat.size
            if score > best_score:
                best_score = score
                best_next = nxt
        if best_next < 0 or best_score <= 0.0:
            break
        for j, flat in from_pins[curr_pin]:
            if j == best_next:
                residual_flat[flat] = np.maximum(residual_flat[flat] - thread_weight, -0.25)
                break
        pin_seq.append(best_next)
        recent_list.append(best_next)
        recent_set.add(best_next)
        if len(recent_list) > max_recent:
            recent_set.discard(recent_list.pop(0))
        curr_pin = best_next

    # Render high-resolution silk-thread illustration
    supersample = out_size * 2
    bg_col = (10, 12, 18) if dark_mode else (246, 243, 236)
    canvas = np.full((supersample, supersample, 3), bg_col, dtype=np.float32)

    s_center = supersample * 0.5
    s_radius = supersample * 0.455
    s_pins = [
        (
            int(round(s_center + s_radius * math.cos(a))),
            int(round(s_center + s_radius * math.sin(a))),
        )
        for a in angles
    ]

    # Subtle radial slate glow
    yy, xx = np.mgrid[0:supersample, 0:supersample].astype(np.float32)
    rad_dist = np.sqrt((xx - s_center) ** 2 + (yy - s_center) ** 2) / s_radius
    vignette = np.clip(1.0 - 0.35 * (rad_dist ** 2), 0.55, 1.0)[..., None]
    canvas *= vignette

    # Draw golden-amber & silver-white silk threads additively (ROI-scoped for speed)
    thread_acc = np.zeros((supersample, supersample, 3), dtype=np.float32)
    for step_idx in range(len(pin_seq) - 1):
        p0 = s_pins[pin_seq[step_idx]]
        p1 = s_pins[pin_seq[step_idx + 1]]
        t = step_idx / max(1, len(pin_seq) - 1)
        col = (
            (1.0 - t) * np.array([255.0, 206.0, 124.0])
            + t * np.array([218.0, 235.0, 255.0])
        ).astype(np.float32)
        pad = 2
        xlo = max(0, min(p0[0], p1[0]) - pad)
        xhi = min(supersample, max(p0[0], p1[0]) + pad + 1)
        ylo = max(0, min(p0[1], p1[1]) - pad)
        yhi = min(supersample, max(p0[1], p1[1]) + pad + 1)
        if xhi <= xlo or yhi <= ylo:
            continue
        mask = np.zeros((yhi - ylo, xhi - xlo), dtype=np.uint8)
        cv2.line(mask, (p0[0] - xlo, p0[1] - ylo), (p1[0] - xlo, p1[1] - ylo), 255, thickness=1, lineType=cv2.LINE_AA)
        thread_acc[ylo:yhi, xlo:xhi] += (mask.astype(np.float32) * (0.19 / 255.0))[..., None] * col

    final_arr = np.clip(canvas + thread_acc, 0, 255).astype(np.uint8)
    for px, py in s_pins:
        cv2.circle(final_arr, (px, py), 3, (210, 178, 105), -1, lineType=cv2.LINE_AA)

    thread_hi = Image.fromarray(final_arr, mode="RGB").resize(
        (out_size, out_size), Image.Resampling.LANCZOS
    )

    # Build 3-panel explanatory panel: Sinogram -> Inverse Radon -> 1D String Art
    angles_deg = np.linspace(0.0, 180.0, 90, endpoint=False, dtype=np.float32)
    sino = radon_transform(target_density, angles_deg)
    recon = inverse_radon_fbp(sino, angles_deg)

    p_sz = 360
    sino_norm = np.clip(sino / max(1e-6, sino.max()), 0.0, 1.0)
    sino_col = cv2.applyColorMap((sino_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    sino_rgb = cv2.cvtColor(sino_col, cv2.COLOR_BGR2RGB)
    sino_img = Image.fromarray(sino_rgb).resize((p_sz, p_sz), Image.Resampling.BICUBIC)

    rec_norm = np.clip(recon / max(1e-6, recon.max()), 0.0, 1.0)
    rec_col = cv2.applyColorMap((rec_norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    rec_img = Image.fromarray(cv2.cvtColor(rec_col, cv2.COLOR_BGR2RGB)).resize(
        (p_sz, p_sz), Image.Resampling.BICUBIC
    )
    str_img = thread_hi.resize((p_sz, p_sz), Image.Resampling.LANCZOS)

    font = load_ui_font(13)
    panel = Image.new("RGB", (p_sz * 3 + 40, p_sz + 44), (14, 16, 22))
    draw = ImageDraw.Draw(panel)
    titles = [
        "1. LLM 1D Sinogram (90 Angles)",
        "2. Inverse Radon Reconstruction",
        f"3. 1D Pin Sequence ({len(pin_seq)} Chords)",
    ]
    for idx, (im, title) in enumerate(zip([sino_img, rec_img, str_img], titles)):
        x0 = 10 + idx * (p_sz + 10)
        panel.paste(im, (x0, 34))
        draw.text((x0 + 8, 10), title, fill=(235, 225, 200), font=font)

    return StringArtResult(
        pin_sequence=pin_seq,
        thread_image=thread_hi,
        comparison_panel=panel,
    )
