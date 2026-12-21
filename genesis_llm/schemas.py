"""Validation & sanitisation for LLM-authored visual genomes.

Every genome produced by an LLM backend passes through these validators before it
reaches a renderer. Validators fill missing keys from the default blueprint, clamp
numbers to safe ranges, and reject unknown primitive types, so malformed model
output can never crash or hang a render.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any


class GenomeValidationError(ValueError):
    """Raised when a genome cannot be sanitised into a safe blueprint."""


def _num(value: Any, default: float, lo: float, hi: float, name: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise GenomeValidationError(f"{name} must be a number") from exc
    if not math.isfinite(x):
        x = float(default)
    return max(lo, min(hi, x))


def _color(value: Any, default: tuple[float, ...], name: str, hi: float = 1.0) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != len(default):
        return tuple(float(v) for v in default)
    return tuple(_num(v, float(d), 0.0, hi, name) for v, d in zip(value, default))


def _int(value: Any, default: int, lo: int, hi: int, name: str) -> int:
    try:
        x = int(round(float(value)))
    except (TypeError, ValueError):
        x = default
    return max(lo, min(hi, x))


# --------------------------------------------------------------------------- #
# Causal 4D
# --------------------------------------------------------------------------- #
PRIMITIVE_TYPES = {"sphere", "box", "cylinder", "torus", "arch", "cone_cap"}
MATERIALS = {"terrain", "stone", "plaster", "copper", "beacon"}


def validate_causal_genome(data: dict[str, Any] | None) -> dict[str, Any]:
    from genesis_llm.causal_4d import default_lighthouse_genome

    base = asdict(default_lighthouse_genome())
    src = data if isinstance(data, dict) else {}
    out: dict[str, Any] = {
        "title": str(src.get("title", base["title"]))[:120],
        "terrain_scale": _num(src.get("terrain_scale", base["terrain_scale"]), base["terrain_scale"], 0.02, 1.0, "terrain_scale"),
        "terrain_height": _num(src.get("terrain_height", base["terrain_height"]), base["terrain_height"], 0.5, 8.0, "terrain_height"),
        "canyon_depth": _num(src.get("canyon_depth", base["canyon_depth"]), base["canyon_depth"], 0.0, 5.0, "canyon_depth"),
        "canyon_width": _num(src.get("canyon_width", base["canyon_width"]), base["canyon_width"], 0.3, 12.0, "canyon_width"),
        "age_years": _num(src.get("age_years", base["age_years"]), base["age_years"], 0.0, 500.0, "age_years"),
        "sun_history_dir": tuple(_color(src.get("sun_history_dir", base["sun_history_dir"]), base["sun_history_dir"], "sun_history_dir", hi=2.0)),
        "moss_intensity": _num(src.get("moss_intensity", base["moss_intensity"]), base["moss_intensity"], 0.0, 1.5, "moss_intensity"),
        "rust_drip_intensity": _num(src.get("rust_drip_intensity", base["rust_drip_intensity"]), base["rust_drip_intensity"], 0.0, 1.5, "rust_drip_intensity"),
        "bleach_strength": _num(src.get("bleach_strength", base["bleach_strength"]), base["bleach_strength"], 0.0, 1.0, "bleach_strength"),
        "water_level": _num(src.get("water_level", base["water_level"]), base["water_level"], -3.0, 4.0, "water_level"),
        "wetness": _num(src.get("wetness", base["wetness"]), base["wetness"], 0.0, 1.0, "wetness"),
        "fog_density": _num(src.get("fog_density", base["fog_density"]), base["fog_density"], 0.0, 0.2, "fog_density"),
        "fog_color": _color(src.get("fog_color", base["fog_color"]), base["fog_color"], "fog_color"),
        "sky_zenith": _color(src.get("sky_zenith", base["sky_zenith"]), base["sky_zenith"], "sky_zenith"),
        "sky_horizon": _color(src.get("sky_horizon", base["sky_horizon"]), base["sky_horizon"], "sky_horizon"),
        "sun_dir": tuple(_color(src.get("sun_dir", base["sun_dir"]), base["sun_dir"], "sun_dir", hi=2.0)),
        "sun_color": _color(src.get("sun_color", base["sun_color"]), base["sun_color"], "sun_color", hi=3.0),
        "cam_pos": tuple(_color(src.get("cam_pos", base["cam_pos"]), base["cam_pos"], "cam_pos", hi=60.0)),
        "cam_target": tuple(_color(src.get("cam_target", base["cam_target"]), base["cam_target"], "cam_target", hi=60.0)),
        "fov_deg": _num(src.get("fov_deg", base["fov_deg"]), base["fov_deg"], 20.0, 110.0, "fov_deg"),
        "exposure": _num(src.get("exposure", base["exposure"]), base["exposure"], 0.2, 4.0, "exposure"),
        "bloom_strength": _num(src.get("bloom_strength", base["bloom_strength"]), base["bloom_strength"], 0.0, 2.5, "bloom_strength"),
        "god_ray_strength": _num(src.get("god_ray_strength", base["god_ray_strength"]), base["god_ray_strength"], 0.0, 2.5, "god_ray_strength"),
        "particles": [],
    }
    raw_particles = src.get("particles", base["particles"])
    if isinstance(raw_particles, list):
        for p in raw_particles[:24]:
            if isinstance(p, dict) and isinstance(p.get("pos"), (list, tuple)) and len(p["pos"]) == 3:
                out["particles"].append(
                    {
                        "pos": [_num(v, 0.0, -20.0, 20.0, "particle.pos") for v in p["pos"]],
                        "r": _num(p.get("r", 0.03), 0.03, 0.004, 0.4, "particle.r"),
                        "color": list(_color(p.get("color", (1.0, 0.8, 0.4)), (1.0, 0.8, 0.4), "particle.color")),
                    }
                )

    raw_prims = src.get("primitives", base["primitives"])
    prims: list[dict[str, Any]] = []
    if isinstance(raw_prims, list):
        for p in raw_prims[:48]:
            if not isinstance(p, dict) or p.get("type") not in PRIMITIVE_TYPES:
                continue
            pos = p.get("pos", [0.0, 0.0, 0.0])
            if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                continue
            prim: dict[str, Any] = {
                "type": p["type"],
                "pos": [_num(v, 0.0, -25.0, 25.0, "primitive.pos") for v in pos],
                "mat": p.get("mat") if p.get("mat") in MATERIALS else "stone",
                "smooth": _num(p.get("smooth", 0.08), 0.08, 0.0, 2.0, "primitive.smooth"),
            }
            if p["type"] == "box":
                size = p.get("size", [1.0, 1.0, 1.0])
                if not isinstance(size, (list, tuple)) or len(size) != 3:
                    continue
                prim["size"] = [_num(v, 1.0, 0.05, 12.0, "box.size") for v in size]
            else:
                prim["r"] = _num(p.get("r", 0.5), 0.5, 0.02, 12.0, "primitive.r")
            if p["type"] in ("cylinder", "cone_cap"):
                prim["h"] = _num(p.get("h", 1.0), 1.0, 0.05, 16.0, "primitive.h")
            if p["type"] in ("torus", "arch"):
                prim["R"] = _num(p.get("R", 1.0), 1.0, 0.05, 12.0, "primitive.R")
                prim["r"] = _num(p.get("r", 0.1), 0.1, 0.01, 4.0, "primitive.r")
            prims.append(prim)
    out["primitives"] = prims
    return out


# --------------------------------------------------------------------------- #
# Pareidolia Bézier
# --------------------------------------------------------------------------- #
def validate_pareidolia_genome(data: dict[str, Any] | None) -> dict[str, Any]:
    from genesis_llm.pareidolia_court import default_torii_pareidolia_genome

    base = default_torii_pareidolia_genome()
    base_subjects = [s.__dict__.copy() for s in base.subjects]
    src = data if isinstance(data, dict) else {}
    out: dict[str, Any] = {
        "title": str(src.get("title", base.title))[:120],
        "sky_top": _color(src.get("sky_top", base.sky_top), base.sky_top, "sky_top"),
        "sky_horizon": _color(src.get("sky_horizon", base.sky_horizon), base.sky_horizon, "sky_horizon"),
        "ground_color": _color(src.get("ground_color", base.ground_color), base.ground_color, "ground_color"),
        "horizon_y": _num(src.get("horizon_y", base.horizon_y), base.horizon_y, 0.15, 0.85, "horizon_y"),
        "light_dir_2d": _color(src.get("light_dir_2d", base.light_dir_2d), base.light_dir_2d, "light_dir_2d", hi=2.0),
        "num_strokes": _int(src.get("num_strokes", base.num_strokes), base.num_strokes, 8, 400, "num_strokes"),
        "residual_strokes": _int(src.get("residual_strokes", base.residual_strokes), base.residual_strokes, 0, 200, "residual_strokes"),
        "saboteur_chaos": _num(src.get("saboteur_chaos", base.saboteur_chaos), base.saboteur_chaos, 0.0, 0.5, "saboteur_chaos"),
        "subjects": [],
    }
    raw_subjects = src.get("subjects", base_subjects)
    if isinstance(raw_subjects, list) and raw_subjects:
        for s in raw_subjects[:80]:
            if not isinstance(s, dict):
                continue
            shape = s.get("shape", "ellipse")
            out["subjects"].append(
                {
                    "name": str(s.get("name", "subject"))[:40],
                    "cx": _num(s.get("cx", 0.5), 0.5, -0.2, 1.2, "subject.cx"),
                    "cy": _num(s.get("cy", 0.5), 0.5, -0.2, 1.2, "subject.cy"),
                    "rx": _num(s.get("rx", 0.05), 0.05, 0.003, 0.6, "subject.rx"),
                    "ry": _num(s.get("ry", 0.05), 0.05, 0.003, 0.6, "subject.ry"),
                    "angle_deg": _num(s.get("angle_deg", 0.0), 0.0, -180.0, 180.0, "subject.angle_deg"),
                    "color": list(_color(s.get("color", (0.5, 0.5, 0.5)), (0.5, 0.5, 0.5), "subject.color")),
                    "weight": _num(s.get("weight", 1.0), 1.0, 0.05, 8.0, "subject.weight"),
                    "shape": shape if shape in ("ellipse", "crisp") else "ellipse",
                }
            )
    if not out["subjects"]:
        raise GenomeValidationError("pareidolia genome needs at least one valid subject")
    return out


# --------------------------------------------------------------------------- #
# Morphogenesis DNA
# --------------------------------------------------------------------------- #
MORPH_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "coral": (0.032, 0.047, 0.057, 0.0605),
    "mitosis": (0.0367, 0.0367, 0.0649, 0.0649),
    "labyrinth": (0.029, 0.029, 0.057, 0.057),
    "worms": (0.078, 0.078, 0.061, 0.061),
    "spots": (0.03, 0.03, 0.062, 0.062),
}


def validate_morph_dna(data: dict[str, Any] | None) -> dict[str, Any]:
    base = asdict(__import__("genesis_llm.physical_emergence", fromlist=["MorphogenDNA"]).MorphogenDNA())
    src = data if isinstance(data, dict) else {}
    out: dict[str, Any] = {
        "title": str(src.get("title", base["title"]))[:120],
        "size": _int(src.get("size", base["size"]), base["size"], 64, 640, "size"),
        "steps": _int(src.get("steps", base["steps"]), base["steps"], 100, 5000, "steps"),
        "feed_center": _num(src.get("feed_center", base["feed_center"]), base["feed_center"], 0.005, 0.12, "feed_center"),
        "feed_edge": _num(src.get("feed_edge", base["feed_edge"]), base["feed_edge"], 0.005, 0.12, "feed_edge"),
        "kill_center": _num(src.get("kill_center", base["kill_center"]), base["kill_center"], 0.03, 0.075, "kill_center"),
        "kill_edge": _num(src.get("kill_edge", base["kill_edge"]), base["kill_edge"], 0.03, 0.075, "kill_edge"),
        "seed_points": [],
    }
    raw_seeds = src.get("seed_points", base["seed_points"])
    if isinstance(raw_seeds, list):
        for sp in raw_seeds[:40]:
            if isinstance(sp, (list, tuple)) and len(sp) == 3:
                out["seed_points"].append(
                    [_num(v, 0.5, 0.0, 1.0, "seed_point") for v in sp[:2]] + [_num(sp[2], 0.03, 0.004, 0.2, "seed_radius")]
                )
    if not out["seed_points"]:
        out["seed_points"] = [list(sp) for sp in base["seed_points"]]
    return out


# --------------------------------------------------------------------------- #
# Falling sand nozzle commands
# --------------------------------------------------------------------------- #
def validate_sand_commands(data: Any) -> list[dict[str, Any]]:
    base = __import__("genesis_llm.physical_emergence", fromlist=["default_desert_sand_symphony"]).default_desert_sand_symphony()
    raw = data if isinstance(data, list) and data else [asdict(c) for c in base]
    out: list[dict[str, Any]] = []
    for c in raw[:24]:
        if not isinstance(c, dict):
            continue
        fn = c.get("x_fn") if c.get("x_fn") in ("sinusoidal", "sweep", "pulse") else "sinusoidal"
        t0 = _num(c.get("t_start", 0.0), 0.0, 0.0, 1.0, "t_start")
        t1 = _num(c.get("t_end", 1.0), 1.0, 0.0, 1.0, "t_end")
        if t1 <= t0:
            t1 = min(1.0, t0 + 0.05)
        col = c.get("color", [200, 140, 80])
        if not isinstance(col, (list, tuple)) or len(col) != 3:
            col = [200, 140, 80]
        out.append(
            {
                "t_start": t0,
                "t_end": t1,
                "x_fn": fn,
                "x_center": _num(c.get("x_center", 0.5), 0.5, 0.05, 0.95, "x_center"),
                "x_amp": _num(c.get("x_amp", 0.3), 0.3, 0.0, 0.6, "x_amp"),
                "freq": _num(c.get("freq", 1.0), 1.0, 0.1, 12.0, "freq"),
                "radius": _int(c.get("radius", 6), 6, 1, 20, "radius"),
                "color": [max(0, min(255, int(v))) for v in col],
                "density_rate": _num(c.get("density_rate", 1.0), 1.0, 0.05, 1.2, "density_rate"),
            }
        )
    return out
