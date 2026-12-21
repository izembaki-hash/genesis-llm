"""Iterative Pareidolia & Blind Sensory Courtroom with Quadratic Bézier Splatting.

Starts from pure random chaotic Bézier curves (Step 0), then evolves the
canvas through competing Sensory Court Judges using differentiable
Quadratic Bézier Splatting in PyTorch:
  - Tier 0 (Atmospheric Washes): broad soft background curves.
  - Tier 1 (Architectural & Landscape Curves): crisp curved strokes via Porter-Duff OVER.
  - Tier 2 (Detail + Closed-Loop Residual Curves): dynamically spawned at the
    highest spatial error hotspots mid-optimization for razor-sharp details.

Exports both high-resolution PNGs and clean, resolution-independent vector SVGs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from genesis_llm.utils import load_ui_font


@dataclass
class PareidoliaSubject:
    """Loose semantic anchor seen by the Pareidolia Oracle inside chaos."""

    name: str
    cx: float  # [0, 1]
    cy: float  # [0, 1]
    rx: float
    ry: float
    angle_deg: float
    color: tuple[float, float, float]
    weight: float = 1.0
    shape: str = "ellipse"  # ellipse, crisp


@dataclass
class PareidoliaGenome:
    """LLM-authored aesthetic & perceptual courtroom blueprint."""

    title: str = "Solitary Crimson Torii in Mist"
    sky_top: tuple[float, float, float] = (0.06, 0.10, 0.19)
    sky_horizon: tuple[float, float, float] = (0.88, 0.44, 0.28)
    ground_color: tuple[float, float, float] = (0.05, 0.08, 0.12)
    horizon_y: float = 0.62
    light_dir_2d: tuple[float, float] = (-0.65, -0.75)
    num_strokes: int = 160
    residual_strokes: int = 60
    saboteur_chaos: float = 0.10
    subjects: list[PareidoliaSubject] = field(default_factory=list)


def default_torii_pareidolia_genome() -> PareidoliaGenome:
    """Poetic Japanese mist & Torii gate scene for Bézier Pareidolia emergence."""
    return PareidoliaGenome(
        title="Crimson Torii & Lantern Boat (Bézier Vector Splatting)",
        sky_top=(0.03, 0.06, 0.15),
        sky_horizon=(0.95, 0.45, 0.25),
        ground_color=(0.03, 0.05, 0.09),
        horizon_y=0.63,
        light_dir_2d=(-0.6, -0.8),
        num_strokes=160,
        residual_strokes=60,
        saboteur_chaos=0.10,
        subjects=[
            # Glowing golden setting sun behind mist
            PareidoliaSubject("sun_halo", 0.33, 0.38, 0.22, 0.17, -6.0, (0.98, 0.48, 0.24), weight=1.2, shape="ellipse"),
            PareidoliaSubject("sun", 0.33, 0.38, 0.058, 0.058, 0.0, (1.0, 0.93, 0.68), weight=3.2, shape="crisp"),
            # Distant misty mountain ridges
            PareidoliaSubject("mtn_left", 0.18, 0.59, 0.34, 0.11, -9.0, (0.11, 0.12, 0.22), weight=1.8, shape="crisp"),
            PareidoliaSubject("mtn_right", 0.80, 0.57, 0.38, 0.13, 10.0, (0.08, 0.10, 0.19), weight=1.8, shape="crisp"),
            # Torii gate left & right vermilion pillars
            PareidoliaSubject("pillar_l", 0.51, 0.535, 0.012, 0.135, -1.5, (0.88, 0.15, 0.11), weight=3.4, shape="crisp"),
            PareidoliaSubject("pillar_r", 0.67, 0.535, 0.012, 0.135, 1.5, (0.84, 0.13, 0.10), weight=3.4, shape="crisp"),
            # Torii stone bases
            PareidoliaSubject("base_l", 0.51, 0.632, 0.018, 0.018, 0.0, (0.12, 0.10, 0.14), weight=2.4, shape="crisp"),
            PareidoliaSubject("base_r", 0.67, 0.632, 0.018, 0.018, 0.0, (0.12, 0.10, 0.14), weight=2.4, shape="crisp"),
            # Curved kasagi upturned eaves (center + flared wings)
            PareidoliaSubject("kasagi_mid", 0.59, 0.395, 0.132, 0.012, 0.0, (0.90, 0.17, 0.12), weight=3.5, shape="crisp"),
            PareidoliaSubject("kasagi_l", 0.452, 0.383, 0.042, 0.010, 15.0, (0.86, 0.15, 0.11), weight=3.2, shape="crisp"),
            PareidoliaSubject("kasagi_r", 0.728, 0.383, 0.042, 0.010, -15.0, (0.86, 0.15, 0.11), weight=3.2, shape="crisp"),
            # Lower nuki tie-beam & central gakuzuka tablet
            PareidoliaSubject("nuki", 0.59, 0.445, 0.112, 0.009, 0.0, (0.76, 0.12, 0.09), weight=2.9, shape="crisp"),
            PareidoliaSubject("tablet", 0.59, 0.420, 0.011, 0.019, 0.0, (0.16, 0.09, 0.09), weight=2.7, shape="crisp"),
            # Water reflection of sun & torii
            PareidoliaSubject("sun_refl", 0.33, 0.78, 0.036, 0.15, 0.0, (0.98, 0.66, 0.34), weight=1.9, shape="ellipse"),
            PareidoliaSubject("torii_refl", 0.59, 0.80, 0.090, 0.13, 0.0, (0.55, 0.12, 0.12), weight=1.6, shape="ellipse"),
            # (Mist is rendered as a smooth gradient haze in _build_pareidolia_target, not as an ellipse)
            # Silhouette boatman on the left lake + warm lantern
            PareidoliaSubject("boat", 0.24, 0.72, 0.056, 0.008, -2.0, (0.03, 0.04, 0.07), weight=2.9, shape="crisp"),
            PareidoliaSubject("boatman", 0.215, 0.694, 0.008, 0.021, 6.0, (0.03, 0.04, 0.07), weight=2.8, shape="crisp"),
            PareidoliaSubject("boat_lantern", 0.285, 0.70, 0.010, 0.010, 0.0, (1.0, 0.88, 0.42), weight=3.0, shape="crisp"),
            # Foreground framing pine branch & blossoms on upper right
            PareidoliaSubject("branch_main", 0.89, 0.15, 0.15, 0.010, -21.0, (0.04, 0.04, 0.07), weight=2.4, shape="crisp"),
            PareidoliaSubject("branch_twig", 0.80, 0.22, 0.075, 0.006, 18.0, (0.04, 0.04, 0.07), weight=2.1, shape="crisp"),
        ],
    )


class SensoryCourtPainter:
    """Differentiable Quadratic Bézier Splatting optimizer governed by Blind Court Judges."""

    BEADS_PER_CURVE = 9
    # Peak tensor elements allowed per splatting chunk (bounds CPU RAM on large canvases)
    MAX_CHUNK_ELEMENTS = 30_000_000

    def __init__(self, genome: PareidoliaGenome, seed: int = 123) -> None:
        self.g = genome
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.last_svg: str = ""

    def _build_pareidolia_target(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the semantic attraction field + saliency weight map."""
        yy = torch.linspace(0.0, 1.0, h)[:, None].expand(h, w)
        xx = torch.linspace(0.0, 1.0, w)[None, :].expand(h, w)

        hy = self.g.horizon_y
        sky_t = torch.clamp(yy / max(1e-4, hy), 0.0, 1.0)
        sky_top = torch.tensor(self.g.sky_top, dtype=torch.float32)
        sky_hor = torch.tensor(self.g.sky_horizon, dtype=torch.float32)
        gnd_col = torch.tensor(self.g.ground_color, dtype=torch.float32)

        sky = sky_top * (1.0 - sky_t[..., None] ** 1.3) + sky_hor * (sky_t[..., None] ** 1.3)
        water_t = torch.clamp((yy - hy) / max(1e-4, 1.0 - hy), 0.0, 1.0)
        water = sky_hor * 0.42 * (1.0 - water_t[..., None] ** 0.7) + gnd_col * (water_t[..., None] ** 0.7)

        field = torch.where((yy < hy)[..., None], sky, water)
        saliency = torch.ones((h, w), dtype=torch.float32) * 0.35

        for subj in self.g.subjects:
            ang = math.radians(subj.angle_deg)
            ca, sa = math.cos(ang), math.sin(ang)
            dx = xx - subj.cx
            dy = yy - subj.cy
            rx_rot = dx * ca + dy * sa
            ry_rot = -dx * sa + dy * ca
            d2 = (rx_rot / max(1e-4, subj.rx)) ** 2 + (ry_rot / max(1e-4, subj.ry)) ** 2
            if subj.shape == "crisp":
                alpha = torch.exp(-0.5 * (d2 ** 2.2) * 1.65)
            else:
                alpha = torch.exp(-0.5 * d2 * 1.45)
            col = torch.tensor(subj.color, dtype=torch.float32)
            blend = torch.clamp(alpha * 0.96, 0.0, 0.98)[..., None]
            field = field * (1.0 - blend) + col * blend
            saliency = torch.maximum(saliency, alpha * subj.weight)

        # Smooth drifting mist ribbon around the horizon (gradient haze, no hard banding)
        haze_wide = torch.exp(-((yy - hy) / 0.085) ** 2) * 0.16
        haze_core = torch.exp(-((yy - hy) / 0.026) ** 2) * 0.26
        mist = torch.tensor((0.80, 0.62, 0.58), dtype=torch.float32)
        haze = torch.clamp(haze_wide + haze_core, 0.0, 0.42)[..., None]
        field = field * (1.0 - haze) + mist * haze
        return torch.clamp(field, 0.0, 1.0), saliency

    @staticmethod
    def _decode_curves(
        params: dict[str, torch.Tensor],
        b1: int,
        b2: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode unconstrained tensors into bounded Quadratic Bézier curves."""
        n = params["p0"].shape[0]
        b1 = min(n, max(0, b1))
        b2 = min(n, max(b1, b2))
        p0 = torch.sigmoid(params["p0"])  # (N, 2)

        span_scale = torch.empty((n, 1), dtype=p0.dtype, device=p0.device)
        span_scale[:b1] = 0.42
        span_scale[b1:b2] = 0.24
        span_scale[b2:] = 0.11

        p2 = torch.clamp(p0 + span_scale * torch.tanh(params["delta"]), 0.0, 1.0)
        mid = 0.5 * (p0 + p2)
        p1 = torch.clamp(mid + span_scale * 0.55 * torch.tanh(params["bend"]), 0.0, 1.0)

        w_end_raw = torch.sigmoid(params["w_end"])
        w_mid_raw = torch.sigmoid(params["w_mid"])
        w_end = torch.empty_like(w_end_raw)
        w_mid = torch.empty_like(w_mid_raw)
        # Tier 0: broad washes; Tier 1: medium brushwork; Tier 2: razor-sharp detail splines
        w_end[:b1] = 0.018 + 0.066 * w_end_raw[:b1]
        w_mid[:b1] = 0.030 + 0.105 * w_mid_raw[:b1]
        w_end[b1:b2] = 0.0026 + 0.020 * w_end_raw[b1:b2]
        w_mid[b1:b2] = 0.0052 + 0.038 * w_mid_raw[b1:b2]
        w_end[b2:] = 0.0009 + 0.0065 * w_end_raw[b2:]
        w_mid[b2:] = 0.0018 + 0.0135 * w_mid_raw[b2:]

        rgb = torch.sigmoid(params["rgb"])
        alpha = 0.06 + 0.90 * torch.sigmoid(params["alpha"])
        return p0, p1, p2, w_end, w_mid, rgb, alpha

    @classmethod
    def render_bezier_curves(
        cls,
        params: dict[str, torch.Tensor],
        h: int,
        w: int,
        bg_color: torch.Tensor,
        b1: int,
        b2: int,
        chunk_size: int = 28,
    ) -> torch.Tensor:
        """Render Quadratic Bézier curves via oriented bead splatting + 3-tier Porter-Duff."""
        p0, p1, p2, w_end, w_mid, rgb, alpha = cls._decode_curves(params, b1, b2)
        n = p0.shape[0]
        b1 = min(n, max(0, b1))
        b2 = min(n, max(b1, b2))
        m = cls.BEADS_PER_CURVE

        t = torch.linspace(0.0, 1.0, m, dtype=p0.dtype, device=p0.device)[None, :, None]
        omt = 1.0 - t
        # Quadratic Bézier positions B(t) and tangents B'(t) -> (N, M, 2)
        pos = (omt ** 2) * p0[:, None, :] + 2.0 * omt * t * p1[:, None, :] + (t ** 2) * p2[:, None, :]
        tang = 2.0 * omt * (p1 - p0)[:, None, :] + 2.0 * t * (p2 - p1)[:, None, :]
        tang_norm = torch.norm(tang, dim=-1, keepdim=True) + 1e-5
        seg_len = tang_norm[..., 0] / max(1.0, float(m - 1))
        theta = torch.atan2(tang[..., 1], tang[..., 0])

        # Tapered width profile along curve parameter t
        t_1d = t[0, :, 0][None, :]
        taper = w_end[:, None] + (w_mid - w_end)[:, None] * (4.0 * t_1d * (1.0 - t_1d))
        rx = torch.clamp(torch.maximum(seg_len * 0.78, taper * 1.15), min=0.002)
        ry = torch.clamp(taper, min=0.0015)

        yy = torch.linspace(0.0, 1.0, h)[None, :, None]
        xx = torch.linspace(0.0, 1.0, w)[None, None, :]

        # Adaptive chunk size keeps peak RAM bounded on high-resolution canvases
        eff_chunk = max(1, min(chunk_size, int(cls.MAX_CHUNK_ELEMENTS / max(1, m * h * w))))
        canvas = bg_color.view(1, 1, 3).expand(h, w, 3).clone()
        tiers = [(0, b1, 1.15), (b1, b2, 2.05), (b2, n, 3.05)]
        for s_idx, e_idx, sharpness in tiers:
            if e_idx <= s_idx:
                continue
            sum_w = torch.zeros((h, w), dtype=p0.dtype, device=p0.device)
            sum_wc = torch.zeros((h, w, 3), dtype=p0.dtype, device=p0.device)

            # Chunked splatting keeps peak CPU RAM small and L3-cache hot
            for c0 in range(s_idx, e_idx, eff_chunk):
                c1 = min(e_idx, c0 + eff_chunk)
                # Flatten curves x beads into (K, 1, 1)
                bx = pos[c0:c1, :, 0].reshape(-1)[:, None, None]
                by = pos[c0:c1, :, 1].reshape(-1)[:, None, None]
                brx = rx[c0:c1, :].reshape(-1)[:, None, None]
                bry = ry[c0:c1, :].reshape(-1)[:, None, None]
                bth = theta[c0:c1, :].reshape(-1)[:, None, None]
                bcol = rgb[c0:c1, None, :].expand(-1, m, -1).reshape(-1, 3)[:, None, None, :]
                balp = alpha[c0:c1, None].expand(-1, m).reshape(-1)[:, None, None]

                ca = torch.cos(bth)
                sa = torch.sin(bth)
                dx = xx - bx
                dy = yy - by
                u = dx * ca + dy * sa
                v = -dx * sa + dy * ca
                d2 = (u / brx) ** 2 + (v / bry) ** 2
                bead_w = torch.exp(-0.5 * (torch.clamp(d2, 0.0, 26.0) ** sharpness)) * balp

                # Sum RGB channels one at a time to avoid allocating a (K,h,w,3) tensor
                sum_w = sum_w + torch.sum(bead_w, dim=0)
                for channel in range(3):
                    sum_wc[..., channel] = sum_wc[..., channel] + torch.sum(
                        bead_w * bcol[..., channel], dim=0
                    )

            layer_rgb = sum_wc / (sum_w[..., None] + 1e-4)
            layer_cov = 1.0 - torch.exp(-sum_w * 0.45)
            canvas = canvas * (1.0 - layer_cov[..., None]) + layer_rgb * layer_cov[..., None]

        return torch.clamp(canvas, 0.0, 1.0)

    def _spawn_residual_curves(
        self,
        params: dict[str, torch.Tensor],
        err_map: torch.Tensor,
        target: torch.Tensor,
        num_new: int,
    ) -> dict[str, torch.Tensor]:
        """Closed-loop critic: spawn crisp micro-Bézier curves at highest-error pixels."""
        if num_new <= 0:
            return params
        h, w = err_map.shape
        # Smooth error and keep only local maxima (non-maximum suppression) so new
        # detail splines land on coherent missed features instead of duplicating hotspots.
        err_smooth = F.avg_pool2d(err_map[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
        peak_pool = F.max_pool2d(err_smooth[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
        is_peak = (err_smooth >= peak_pool - 1e-9) & (err_smooth > err_smooth.mean())
        peak_idx = torch.nonzero(is_peak.reshape(-1), as_tuple=False).reshape(-1)
        flat_probs = torch.pow(torch.clamp(err_smooth.reshape(-1), min=1e-8), 1.4)
        flat_probs = flat_probs / torch.sum(flat_probs)
        if peak_idx.numel() >= num_new:
            peak_probs = flat_probs[peak_idx]
            picks = peak_idx[torch.multinomial(peak_probs / torch.sum(peak_probs), num_samples=num_new, replacement=False)]
        elif peak_idx.numel() > 0:
            picks = torch.cat(
                [
                    peak_idx,
                    torch.multinomial(flat_probs, num_samples=num_new - peak_idx.numel(), replacement=False),
                ]
            )
        else:
            picks = torch.multinomial(flat_probs, num_samples=num_new, replacement=False)

        ys = (picks // w).float() / max(1.0, float(h - 1))
        xs = (picks % w).float() / max(1.0, float(w - 1))
        eps = 1e-4
        px_clamped = torch.clamp(xs, eps, 1.0 - eps)
        py_clamped = torch.clamp(ys, eps, 1.0 - eps)
        p0_raw = torch.log(torch.stack([px_clamped, py_clamped], dim=-1) / (1.0 - torch.stack([px_clamped, py_clamped], dim=-1)))

        # Sample target color directly at each hotspot so new curves immediately heal errors
        iy = torch.clamp((picks // w), 0, h - 1)
        ix = torch.clamp((picks % w), 0, w - 1)
        t_col = torch.clamp(target[iy, ix], 0.02, 0.98)
        rgb_raw = torch.log(t_col / (1.0 - t_col))

        new_p0 = torch.cat([params["p0"].detach(), p0_raw], dim=0)
        new_delta = torch.cat([params["delta"].detach(), torch.randn(num_new, 2) * 0.6], dim=0)
        new_bend = torch.cat([params["bend"].detach(), torch.randn(num_new, 2) * 0.4], dim=0)
        new_wend = torch.cat([params["w_end"].detach(), torch.full((num_new,), -1.2)], dim=0)
        new_wmid = torch.cat([params["w_mid"].detach(), torch.full((num_new,), -0.4)], dim=0)
        new_rgb = torch.cat([params["rgb"].detach(), rgb_raw], dim=0)
        new_alpha = torch.cat([params["alpha"].detach(), torch.full((num_new,), 0.8)], dim=0)

        return {
            "p0": torch.nn.Parameter(new_p0),
            "delta": torch.nn.Parameter(new_delta),
            "bend": torch.nn.Parameter(new_bend),
            "w_end": torch.nn.Parameter(new_wend),
            "w_mid": torch.nn.Parameter(new_wmid),
            "rgb": torch.nn.Parameter(new_rgb),
            "alpha": torch.nn.Parameter(new_alpha),
        }

    def export_svg(
        self,
        params: dict[str, torch.Tensor],
        b1: int,
        b2: int,
        width: int = 1200,
        height: int = 800,
    ) -> str:
        """Export converged Quadratic Bézier curves as crisp native vector SVG."""
        with torch.no_grad():
            p0, p1, p2, w_end, w_mid, rgb, alpha = self._decode_curves(params, b1, b2)

        def _hex(c: torch.Tensor) -> str:
            r, g, b = (int(np.clip(float(v) * 255.0, 0, 255)) for v in c)
            return f"#{r:02x}{g:02x}{b:02x}"

        sky_top_hex = _hex(torch.tensor(self.g.sky_top) * 0.65)
        sky_hor_hex = _hex(torch.tensor(self.g.sky_horizon))
        gnd_hex = _hex(torch.tensor(self.g.ground_color))
        hy_pct = int(round(self.g.horizon_y * 100))

        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
            f'  <title>{escape(self.g.title)}</title>',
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
            f'  <rect width="{width}" height="{height}" fill="url(#backdrop)"/>',
        ]

        n = p0.shape[0]
        b1 = min(n, max(0, b1))
        b2 = min(n, max(b1, b2))
        tiers = [
            ("tier-0-washes", 0, b1, ' filter="url(#mistBlur)"', 0.55),
            ("tier-1-architecture", b1, b2, "", 0.85),
            ("tier-2-detail-residuals", b2, n, "", 0.92),
        ]
        scale_ref = min(width, height)
        for gid, s_idx, e_idx, attr, op_scale in tiers:
            lines.append(f'  <g id="{gid}"{attr}>')
            for i in range(s_idx, e_idx):
                x0, y0 = float(p0[i, 0]) * width, float(p0[i, 1]) * height
                x1, y1 = float(p1[i, 0]) * width, float(p1[i, 1]) * height
                x2, y2 = float(p2[i, 0]) * width, float(p2[i, 1]) * height
                sw = max(1.0, float(0.62 * w_mid[i] + 0.38 * w_end[i]) * scale_ref * 1.75)
                col_hex = _hex(rgb[i])
                op = min(0.95, float(alpha[i]) * op_scale)
                lines.append(
                    f'    <path d="M {x0:.1f},{y0:.1f} Q {x1:.1f},{y1:.1f} {x2:.1f},{y2:.1f}" '
                    f'fill="none" stroke="{col_hex}" stroke-width="{sw:.1f}" '
                    f'stroke-linecap="round" stroke-opacity="{op:.2f}"/>'
                )
            lines.append("  </g>")

        lines.append("</svg>")
        return "\n".join(lines)

    @staticmethod
    def _ssim_loss(pred: torch.Tensor, target: torch.Tensor, window: int = 7) -> torch.Tensor:
        """Differentiable (1 - SSIM) structural loss with a separable Gaussian window."""
        coords = torch.arange(window, dtype=torch.float32) - window // 2
        g = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        g = g / g.sum()
        w2 = (g[:, None] * g[None, :]).view(1, 1, window, window).repeat(3, 1, 1, 1)
        pad = window // 2
        mu1 = F.conv2d(pred.permute(2, 0, 1)[None], w2, padding=pad, groups=3)
        mu2 = F.conv2d(target.permute(2, 0, 1)[None], w2, padding=pad, groups=3)
        s1 = F.conv2d((pred * pred).permute(2, 0, 1)[None], w2, padding=pad, groups=3) - mu1 * mu1
        s2 = F.conv2d((target * target).permute(2, 0, 1)[None], w2, padding=pad, groups=3) - mu2 * mu2
        s12 = F.conv2d((pred * target).permute(2, 0, 1)[None], w2, padding=pad, groups=3) - mu1 * mu2
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
        return 1.0 - ssim.mean()

    def evolve(
        self,
        train_w: int = 180,
        train_h: int = 120,
        out_w: int = 1200,
        out_h: int = 800,
        steps: int = 160,
        svg_path: Path | None = None,
    ) -> tuple[Image.Image, Image.Image, list[dict[str, float]]]:
        """Run Chaos -> Coarse Bézier -> Closed-Loop Residual Spawning -> Final Painting + SVG."""
        target, saliency = self._build_pareidolia_target(train_h, train_w)
        bg = torch.tensor(self.g.sky_top, dtype=torch.float32) * 0.65

        n0 = max(1, self.g.num_strokes)
        b1 = min(n0, max(1, int(n0 * 0.28)))
        b2 = min(n0, max(b1, int(n0 * 0.72)))

        # Step 0: Pure Chaotic Quadratic Bézier Initialization!
        params = {
            "p0": torch.nn.Parameter(torch.randn(n0, 2) * 1.15),
            "delta": torch.nn.Parameter(torch.randn(n0, 2) * 1.1),
            "bend": torch.nn.Parameter(torch.randn(n0, 2) * 1.0),
            "w_end": torch.nn.Parameter(torch.randn(n0) * 0.9 - 0.5),
            "w_mid": torch.nn.Parameter(torch.randn(n0) * 0.9 - 0.2),
            "rgb": torch.nn.Parameter(torch.randn(n0, 3) * 1.3),
            "alpha": torch.nn.Parameter(torch.randn(n0) * 0.6 - 0.2),
        }

        opt = torch.optim.Adam(list(params.values()), lr=0.075)
        spawn_step = max(2, steps // 2)
        # Closed-loop residual spawning: 3 error-peak batches for long runs, 1 batch for short runs
        total_res = max(0, self.g.residual_strokes) if steps >= 8 else 0
        if total_res > 0 and steps >= 12:
            r1 = total_res * 3 // 10
            r2 = total_res * 4 // 10
            spawn_schedule = {
                max(2, steps // 3): r1,
                spawn_step: r2,
                max(spawn_step + 1, (2 * steps) // 3): max(0, total_res - r1 - r2),
            }
        elif total_res > 0:
            spawn_schedule = {spawn_step: total_res}
        else:
            spawn_schedule = {}
        stage_indices = {0, max(1, steps // 3), spawn_step, steps - 1}
        stage_frames: list[Image.Image] = []
        history: list[dict[str, float]] = []

        for step in range(steps):
            opt.zero_grad()
            img = self.render_bezier_curves(params, train_h, train_w, bg, b1, b2)

            # Judge 1 & 4: Pareidolia semantic attraction (MSE + saliency-weighted L1)
            diff = img - target
            err_spatial = torch.mean(diff ** 2, dim=-1) * saliency
            l_pareidolia = torch.mean(err_spatial)
            l_l1 = torch.mean(torch.abs(diff) * saliency[..., None])
            l_ssim = self._ssim_loss(img, target)

            # Judge 2: Multi-scale Chiaroscuro Contrast & Edge Drama
            lum_pred = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
            lum_targ = target[..., 0] * 0.299 + target[..., 1] * 0.587 + target[..., 2] * 0.114
            gx_p = lum_pred[:, 1:] - lum_pred[:, :-1]
            gy_p = lum_pred[1:, :] - lum_pred[:-1, :]
            gx_t = lum_targ[:, 1:] - lum_targ[:, :-1]
            gy_t = lum_targ[1:, :] - lum_targ[:-1, :]
            gx_p2 = lum_pred[:, 2:] - lum_pred[:, :-2]
            gy_p2 = lum_pred[2:, :] - lum_pred[:-2, :]
            gx_t2 = lum_targ[:, 2:] - lum_targ[:, :-2]
            gy_t2 = lum_targ[2:, :] - lum_targ[:-2, :]
            l_chiaroscuro = (
                F.mse_loss(gx_p, gx_t)
                + F.mse_loss(gy_p, gy_t)
                + 0.5 * (F.mse_loss(gx_p2, gx_t2) + F.mse_loss(gy_p2, gy_t2))
            )

            # Judge 3: Saboteur Penalty against excessively fat detail strokes
            w_slice = params["w_mid"][b1:] if params["w_mid"].shape[0] > b1 else params["w_mid"]
            w_mid_act = torch.sigmoid(w_slice)
            l_painterly = torch.mean(w_mid_act ** 2) * 0.008

            loss = (
                0.55 * l_pareidolia
                + 0.85 * l_l1
                + 0.35 * l_ssim
                + 3.2 * l_chiaroscuro
                + l_painterly
            )
            loss.backward()
            opt.step()

            # Saboteur Agent: injects gentle artistic jitter early, cools over time
            if step in (16, 40):
                with torch.no_grad():
                    temp = self.g.saboteur_chaos * (1.0 - step / float(steps))
                    params["bend"].add_(torch.randn_like(params["bend"]) * temp * 1.4)
                    params["rgb"].add_(torch.randn_like(params["rgb"]) * temp * 0.8)

            # Closed-loop perceptual residual spawning at error peaks (multi-stage)
            if step in spawn_schedule and spawn_schedule[step] > 0:
                with torch.no_grad():
                    params = self._spawn_residual_curves(
                        params, err_spatial.detach(), target, spawn_schedule[step]
                    )
                opt = torch.optim.Adam(list(params.values()), lr=0.048 if step != spawn_step else 0.055)

            if step in stage_indices:
                with torch.no_grad():
                    mid = self.render_bezier_curves(params, 280, 420, bg, b1, b2)
                    arr = np.clip(mid.numpy() * 255.0, 0, 255).astype(np.uint8)
                    stage_frames.append(Image.fromarray(arr, mode="RGB"))
                    history.append(
                        {
                            "step": float(step),
                            "curves": float(params["p0"].shape[0]),
                            "pareidolia_loss": float(l_pareidolia.item()),
                            "chiaroscuro_loss": float(l_chiaroscuro.item()),
                            "ssim_loss": float(l_ssim.item()),
                            "total_loss": float(loss.item()),
                        }
                    )

        # Render final high-resolution painterly canvas & export crisp SVG
        with torch.no_grad():
            hi = self.render_bezier_curves(params, out_h, out_w, bg, b1, b2).numpy()
            grain = self.rng.normal(0.0, 0.010, size=(out_h, out_w, 1)).astype(np.float32)
            hi = np.clip(hi + grain, 0.0, 1.0)
            final_img = Image.fromarray((hi * 255.0).astype(np.uint8), mode="RGB")

        self.last_svg = self.export_svg(params, b1, b2, width=out_w, height=out_h)
        if svg_path is not None:
            svg_path.parent.mkdir(parents=True, exist_ok=True)
            svg_path.write_text(self.last_svg, encoding="utf-8")

        # Assemble 4-stage Pareidolia evolution strip
        pw, ph = 420, 280
        font = load_ui_font(13)
        strip = Image.new("RGB", (pw * 2 + 24, ph * 2 + 24), (12, 13, 17))
        draw = ImageDraw.Draw(strip)
        labels = [
            "Step 0: Pure Random Bézier Chaos",
            f"Step {max(1, steps // 3)}: Coarse Pareidolia Splines",
            f"Step {spawn_step}: Closed-Loop Residual Spawn (+{self.g.residual_strokes})",
            f"Step {steps - 1}: Final Vector & Chiaroscuro Polish",
        ]
        coords = [(8, 8), (pw + 16, 8), (8, ph + 16), (pw + 16, ph + 16)]
        for frame, lbl, (x0, y0) in zip(stage_frames, labels, coords):
            strip.paste(frame, (x0, y0))
            draw.rectangle([x0, y0, x0 + pw, y0 + 25], fill=(10, 12, 16))
            draw.text((x0 + 8, y0 + 5), lbl, fill=(240, 225, 200), font=font)

        return final_img, strip, history
