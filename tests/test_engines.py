"""Smoke and invariant tests for Genesis-LLM synthesis engines."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from genesis_llm.causal_4d import Causal4DRenderer, default_lighthouse_genome
from genesis_llm.cat_eating import CatEatingRenderer, choreography_at
from genesis_llm.llm_client import LogitProbeResult, shannon_entropy
from genesis_llm.logit_quadtree import COLOR_VOCAB, render_logit_quadtree
from genesis_llm.pareidolia_court import SensoryCourtPainter, default_torii_pareidolia_genome
from genesis_llm.physical_emergence import (
    MorphogenDNA,
    SandNozzleCommand,
    render_falling_sand,
    render_fourier_wave_painting,
    render_morphogenesis,
)
from genesis_llm.tomography_string import (
    build_llm_sinogram_scene,
    inverse_radon_fbp,
    weave_string_art,
)
from genesis_llm.video_studio import (
    render_fourier_eclipse_video,
    write_mp4,
)


class GenesisEngineTests(unittest.TestCase):
    def test_shannon_entropy_bounds(self) -> None:
        uniform = {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}
        certain = {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0}
        self.assertAlmostEqual(shannon_entropy(uniform), 1.0, places=5)
        self.assertAlmostEqual(shannon_entropy(certain), 0.0, places=5)

    def test_causal_4d_render_shape(self) -> None:
        renderer = Causal4DRenderer(default_lighthouse_genome())
        img = renderer.render_act(width=120, height=80, act=4)
        self.assertEqual(img.size, (120, 80))

    def test_inverse_radon_and_string_art(self) -> None:
        density, angles, sino = build_llm_sinogram_scene(size=64)
        recon = inverse_radon_fbp(sino, angles)
        self.assertEqual(recon.shape, (64, 64))
        self.assertGreater(float(np.max(recon)), 0.0)
        res = weave_string_art(density, num_pins=48, num_strings=60, out_size=128)
        self.assertGreater(len(res.pin_sequence), 10)
        self.assertEqual(res.thread_image.size, (128, 128))

    def test_physical_emergence_engines(self) -> None:
        morpho = render_morphogenesis(MorphogenDNA(size=48, steps=40), out_size=64)
        self.assertEqual(morpho.size, (64, 64))

        sand = render_falling_sand(
            [SandNozzleCommand(0.0, 1.0, "sinusoidal", 0.5, 0.2, 1.0, 2, (200, 140, 80))],
            width=60,
            height=40,
            total_steps=30,
            out_size=(120, 80),
        )
        self.assertEqual(sand.size, (120, 80))

        fourier, strip = render_fourier_wave_painting(
            [
                {"kx": 0.0, "ky": 0.5, "phase": 0.0, "amp": [0.5, 0.2, -0.2]},
                {"kx": 2.0, "ky": 2.0, "phase": 0.3, "amp": [0.3, 0.4, 0.1]},
            ],
            size=64,
        )
        self.assertEqual(fourier.size, (64, 64))
        self.assertGreater(strip.width, 64)

    def test_pareidolia_bezier_splatting_and_svg(self) -> None:
        genome = default_torii_pareidolia_genome()
        genome.num_strokes = 18
        genome.residual_strokes = 6
        painter = SensoryCourtPainter(genome, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            svg_out = Path(tmp) / "test.svg"
            final_img, strip, hist = painter.evolve(
                train_w=40, train_h=28, out_w=80, out_h=56, steps=10, svg_path=svg_out
            )
            self.assertEqual(final_img.size, (80, 56))
            self.assertGreater(len(hist), 1)
            # Closed-loop residual spawning added 6 curves at mid-point!
            self.assertEqual(hist[-1]["curves"], 24.0)
            self.assertEqual(strip.width, 420 * 2 + 24)
            svg_text = svg_out.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertIn("<path d=\"M ", svg_text)
            self.assertIn(" Q ", svg_text)

    def test_pareidolia_single_curve_edge_case(self) -> None:
        genome = default_torii_pareidolia_genome()
        genome.num_strokes = 1
        genome.residual_strokes = 0
        painter = SensoryCourtPainter(genome, seed=2)
        final_img, _, hist = painter.evolve(train_w=24, train_h=16, out_w=32, out_h=24, steps=3)
        self.assertEqual(final_img.size, (32, 24))
        self.assertEqual(hist[-1]["curves"], 1.0)

    def test_logit_quadtree_adaptive_split(self) -> None:
        cands = list(COLOR_VOCAB.keys())

        def mock_probe(cx: float, cy: float) -> LogitProbeResult:
            probs = {c: 0.01 for c in cands}
            if cx < 0.5:
                probs["navy"] = 0.90
                top = "navy"
            else:
                probs["gold"] = 0.45
                probs["orange"] = 0.45
                top = "gold"
            z = sum(probs.values())
            probs = {k: v / z for k, v in probs.items()}
            return LogitProbeResult(probs, shannon_entropy(probs), top)

        smooth, board, leaves = render_logit_quadtree(
            mock_probe, size=128, min_depth=2, max_depth=4, entropy_threshold=0.28, use_roberta_baseline_calibration=False
        )
        self.assertEqual(smooth.size, (128, 128))
        self.assertGreater(len(leaves), 16)
        self.assertGreater(board.width, 500)

    def test_edge_cases_empty_and_single(self) -> None:
        self.assertEqual(shannon_entropy({}), 0.0)
        self.assertEqual(shannon_entropy({"only": 1.0}), 0.0)
        self.assertEqual(shannon_entropy({"a": 0.0, "b": 0.0}), 1.0)

        empty_sand = render_falling_sand([], width=40, height=30, total_steps=5, out_size=(80, 60))
        self.assertEqual(empty_sand.size, (80, 60))

        single_fourier, _ = render_fourier_wave_painting(
            [{"kx": 0.0, "ky": 0.0, "phase": 0.0, "amp": [0.1, 0.2, 0.3]}],
            size=32,
        )
        self.assertEqual(single_fourier.size, (32, 32))

    def test_video_studio_mp4_encoding(self) -> None:
        import av

        with tempfile.TemporaryDirectory() as tmp:
            mp4_out = Path(tmp) / "tiny.mp4"
            frames = [np.full((32, 48, 3), i * 30, dtype=np.uint8) for i in range(6)]
            write_mp4(frames, mp4_out, fps=12)
            self.assertTrue(mp4_out.exists())
            self.assertGreater(mp4_out.stat().st_size, 400)
            with av.open(str(mp4_out)) as container:
                decoded = sum(1 for _ in container.decode(video=0))
            self.assertEqual(decoded, 6)

            f_mp4 = Path(tmp) / "fourier.mp4"
            render_fourier_eclipse_video(
                [
                    {"kx": 0.0, "ky": 0.5, "phase": 0.0, "amp": [0.4, 0.2, -0.1]},
                    {"kx": 2.0, "ky": 1.0, "phase": 0.5, "amp": [0.2, 0.3, 0.5]},
                ],
                f_mp4,
                size=32,
                fps=15,
            )
            self.assertGreater(f_mp4.stat().st_size, 500)

    def test_cat_eating_sdf_pose_and_render(self) -> None:
        renderer = CatEatingRenderer()
        p_sniff = choreography_at(0.05)
        p_bite = choreography_at(0.24)
        self.assertGreater(p_bite.head_dip, p_sniff.head_dip)
        frame = renderer.render_pose(p_bite, width=96, height=64)
        self.assertEqual(frame.shape, (64, 96, 3))
        self.assertEqual(frame.dtype, np.uint8)


class AuthoringAndMetricsTests(unittest.TestCase):
    def test_offline_authoring_deterministic_and_theme_aware(self) -> None:
        from genesis_llm.author import author_genome

        a = author_genome("causal_4d", "ancient ruins in the rain", backend="offline", seed=11)
        b = author_genome("causal_4d", "ancient ruins in the rain", backend="offline", seed=11)
        c = author_genome("causal_4d", "ancient ruins in the rain", backend="offline", seed=12)
        self.assertEqual(a.backend, "offline-director")
        self.assertEqual(a.genome, b.genome)
        self.assertNotEqual(a.genome, c.genome)
        self.assertEqual(a.genome["age_years"], 240.0)
        self.assertEqual(a.genome["wetness"], 1.0)
        self.assertEqual(a.genome["title"], "ancient ruins in the rain")

        dark = author_genome("causal_4d", "night over the lake", backend="offline", seed=5)
        self.assertGreater(dark.genome["sun_color"][2], dark.genome["sun_color"][0])
        self.assertGreater(dark.genome["sky_zenith"][2], dark.genome["sky_zenith"][0])
        self.assertEqual(len(dark.genome["primitives"]), len(a.genome["primitives"]))

    def test_authoring_fallback_on_missing_api_key(self) -> None:
        import os
        from unittest import mock

        from genesis_llm.author import author_genome

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("GOOGLE_API_KEY", None)
            res = author_genome("pareidolia", "crimson torii at night", backend="gemini", seed=3)
        self.assertIn("fallback", res.backend)
        self.assertIn("fallback_reason", res.meta)
        self.assertGreaterEqual(len(res.genome["subjects"]), 10)

    def test_genome_validation_clamps_and_sanitises(self) -> None:
        from genesis_llm.schemas import (
            GenomeValidationError,
            validate_causal_genome,
            validate_pareidolia_genome,
            validate_sand_commands,
        )

        g = validate_causal_genome(
            {
                "terrain_scale": 99.0,
                "fog_density": -5.0,
                "exposure": float("nan"),
                "primitives": [
                    {"type": "sphere", "pos": [0, 0, 0], "r": 0.5, "mat": "stone"},
                    {"type": "unknown_shape", "pos": [0, 0, 0]},
                    {"type": "box", "pos": [0, 0, 0], "size": [1, 1, 1], "mat": "stone"},
                ],
            }
        )
        self.assertLessEqual(g["terrain_scale"], 1.0)
        self.assertEqual(g["fog_density"], 0.0)
        self.assertTrue(np.isfinite(g["exposure"]))
        self.assertEqual([p["type"] for p in g["primitives"]], ["sphere", "box"])

        with self.assertRaises(GenomeValidationError):
            validate_pareidolia_genome({"subjects": []})

        cmds = validate_sand_commands(
            [
                {
                    "t_start": 0.0,
                    "t_end": 0.5,
                    "x_fn": "sweep",
                    "x_center": 0.5,
                    "x_amp": 0.2,
                    "freq": 1.0,
                    "radius": 5,
                    "color": [300, -4, 128],
                    "density_rate": 1.0,
                }
            ]
        )
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0]["color"], [255, 0, 128])

    def test_fourier_harmonics_and_palette(self) -> None:
        from run_showcase import build_celestial_fourier_harmonics

        default = build_celestial_fourier_harmonics()
        wider = build_celestial_fourier_harmonics(palette=[[1.2, 0.3, 0.3], [0.1, 0.2, 1.2]], max_k=32)
        self.assertGreater(len(wider), len(default))
        self.assertTrue(any(h["amp"][0] > 0 for h in wider))

    def test_metrics_are_sane_and_deterministic(self) -> None:
        from PIL import Image

        from genesis_llm.metrics import (
            image_metrics_from_array,
            landscape_horizon_band_score,
        )

        rng = np.random.default_rng(0)
        noisy = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        flat = np.full((64, 64, 3), 128, dtype=np.uint8)
        m_noisy = image_metrics_from_array(noisy)
        m_flat = image_metrics_from_array(flat)
        self.assertGreater(m_noisy["sharpness"], m_flat["sharpness"])
        self.assertGreater(m_noisy["entropy"], m_flat["entropy"])
        self.assertEqual(m_flat["rms_contrast"], 0.0)
        band = np.full((64, 32, 3), 40, dtype=np.uint8)
        band[20:30, :, :] = 240
        self.assertGreater(landscape_horizon_band_score(band), 1.0)
        self.assertLess(landscape_horizon_band_score(noisy), 2.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "img.png"
            Image.fromarray(noisy).save(p)
            from genesis_llm.metrics import image_metrics

            self.assertEqual(image_metrics(p)["width"], 64.0)


if __name__ == "__main__":
    unittest.main()
