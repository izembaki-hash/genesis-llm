"""LLM genome-authoring layer: turns a text prompt into a validated visual genome.

Backends:
  - ``offline`` : deterministic prompt-aware art director (keywords -> palette &
    organism/preset choices). Zero network, reproducible with ``seed``.
  - ``openai``  : any OpenAI-compatible endpoint (OpenAI, OpenRouter, Ollama, vLLM)
    configured through ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` / ``GENESIS_MODEL``.
  - ``gemini``  : Google Gemini via the ``google-genai`` SDK (``GEMINI_API_KEY``).

API failures never crash a render: they fall back to the offline director and the
actual backend used is recorded in the returned :class:`AuthorResult`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from genesis_llm.schemas import (
    GenomeValidationError,
    MORPH_PRESETS,
    validate_causal_genome,
    validate_morph_dna,
    validate_pareidolia_genome,
    validate_sand_commands,
)

PARADIGMS = (
    "causal_4d",
    "pareidolia",
    "string_art",
    "morphogenesis",
    "falling_sand",
    "fourier",
    "logit_quadtree",
)

# Theme palettes: (sky_top, sky_horizon, ground, accent)
_THEMES: dict[str, dict[str, Any]] = {
    "default": {
        "sky_top": (0.03, 0.06, 0.15),
        "sky_horizon": (0.95, 0.45, 0.25),
        "ground": (0.03, 0.05, 0.09),
        "accent": (1.0, 0.64, 0.32),
        "fourier": [(1.25, 0.68, 0.30), (0.22, 0.60, 1.05)],
    },
    "night": {
        "sky_top": (0.008, 0.016, 0.055),
        "sky_horizon": (0.16, 0.24, 0.46),
        "ground": (0.01, 0.02, 0.05),
        "accent": (0.72, 0.84, 1.0),
        "fourier": [(0.78, 0.86, 1.15), (0.20, 0.32, 0.85)],
    },
    "emerald": {
        "sky_top": (0.015, 0.08, 0.07),
        "sky_horizon": (0.36, 0.66, 0.40),
        "ground": (0.012, 0.035, 0.03),
        "accent": (1.0, 0.92, 0.55),
        "fourier": [(0.45, 1.05, 0.62), (0.95, 0.82, 0.30)],
    },
    "violet": {
        "sky_top": (0.07, 0.025, 0.16),
        "sky_horizon": (0.62, 0.26, 0.56),
        "ground": (0.035, 0.015, 0.07),
        "accent": (1.0, 0.58, 0.86),
        "fourier": [(1.05, 0.45, 0.95), (0.32, 0.72, 1.05)],
    },
    "crimson": {
        "sky_top": (0.09, 0.015, 0.02),
        "sky_horizon": (0.86, 0.20, 0.15),
        "ground": (0.04, 0.01, 0.015),
        "accent": (1.0, 0.52, 0.30),
        "fourier": [(1.20, 0.36, 0.24), (1.0, 0.78, 0.36)],
    },
    "ocean": {
        "sky_top": (0.015, 0.05, 0.13),
        "sky_horizon": (0.32, 0.52, 0.68),
        "ground": (0.01, 0.04, 0.08),
        "accent": (0.92, 0.95, 0.86),
        "fourier": [(0.55, 0.92, 1.15), (0.18, 0.42, 0.95)],
    },
}

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "night": ("night", "midnight", "moon", "star", "nightmare", "ليل", "ليلاً", "قمر", "نجوم", "منتصف الليل"),
    "emerald": ("forest", "jungle", "emerald", "green", "moss", "غابة", "أخضر", "اخضر", "زمرد", "طبيعة"),
    "violet": ("violet", "purple", "lavender", "magenta", "بنفسجي", "أرجواني", "ارجواني", "وردي"),
    "crimson": ("crimson", "red", "blood", "fire", "torii", "أحمر", "احمر", "قرمزي", "نار", "لهب", "بوابة"),
    "ocean": ("ocean", "sea", "lake", "snow", "ice", "winter", "أزرق", "ازرق", "بحر", "محيط", "ثلج", "شتاء", "جليد"),
}


def detect_theme(prompt: str) -> str:
    p = (prompt or "").lower()
    for theme, words in _KEYWORDS.items():
        if any(w in p for w in words):
            return theme
    return "default"


@dataclass
class AuthorResult:
    paradigm: str
    backend: str
    prompt: str
    seed: int
    genome: Any
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Offline deterministic art director
# --------------------------------------------------------------------------- #
def _offline_causal(prompt: str, seed: int) -> dict[str, Any]:
    from genesis_llm.causal_4d import default_lighthouse_genome

    g = asdict(default_lighthouse_genome())
    theme = detect_theme(prompt)
    p = (prompt or "").lower()
    rng = np.random.default_rng(seed + 101)

    if theme == "night":
        g["sky_zenith"] = (0.003, 0.008, 0.030)
        g["sky_horizon"] = (0.10, 0.17, 0.36)
        g["sun_color"] = (0.72, 0.83, 1.0)
        g["fog_color"] = (0.045, 0.08, 0.17)
        g["fog_density"] = 0.017
        g["exposure"] = 1.05
        g["god_ray_strength"] = 0.40
    elif theme == "emerald":
        g["sky_zenith"] = (0.02, 0.07, 0.06)
        g["sky_horizon"] = (0.34, 0.58, 0.34)
        g["sun_color"] = (1.0, 0.92, 0.62)
        g["fog_color"] = (0.10, 0.20, 0.16)
        g["moss_intensity"] = 1.05
    elif theme == "violet":
        g["sky_zenith"] = (0.07, 0.025, 0.15)
        g["sky_horizon"] = (0.58, 0.24, 0.52)
        g["sun_color"] = (1.0, 0.62, 0.86)
        g["fog_color"] = (0.18, 0.10, 0.24)
    elif theme == "crimson":
        g["sky_zenith"] = (0.09, 0.018, 0.022)
        g["sky_horizon"] = (0.84, 0.22, 0.14)
        g["sun_color"] = (1.0, 0.50, 0.26)
        g["fog_color"] = (0.20, 0.08, 0.08)
    elif theme == "ocean":
        g["sky_zenith"] = (0.015, 0.05, 0.14)
        g["sky_horizon"] = (0.34, 0.52, 0.70)
        g["sun_color"] = (0.94, 0.96, 0.90)
        g["fog_color"] = (0.10, 0.18, 0.28)
        g["fog_density"] = 0.026

    if any(w in p for w in ("rain", "storm", "monsoon", "flood", "مطر", "عاصفة", "عاصفه", "فيضان", "طوفان")):
        g["wetness"] = 1.0
        g["fog_density"] = max(0.024, g["fog_density"])
        g["sky_zenith"] = tuple(c * 0.72 for c in g["sky_zenith"])
        g["bloom_strength"] = 0.72
    if any(w in p for w in ("ancient", "ruin", "old", "قديم", "أثري", "اثري", "خراب", "أطلال")):
        g["age_years"] = 240.0
        g["moss_intensity"] = 1.15
        g["rust_drip_intensity"] = 1.05
    if any(w in p for w in ("sunset", "dusk", "golden", "غروب", "ذهبي", "شفق")):
        g["sky_horizon"] = (0.78, 0.34, 0.16)
        g["sun_color"] = (1.0, 0.66, 0.30)
    g["bloom_strength"] = float(np.clip(g["bloom_strength"] + rng.uniform(-0.05, 0.08), 0.2, 1.2))
    g["sun_dir"] = [
        float(g["sun_dir"][0] + rng.uniform(-0.12, 0.12)),
        float(g["sun_dir"][1]),
        float(g["sun_dir"][2]),
    ]
    if prompt:
        g["title"] = prompt[:100]
    return validate_causal_genome(g)


def _tint_subject_color(color: tuple[float, float, float], theme: dict[str, Any], theme_name: str) -> tuple[float, float, float]:
    if theme_name == "default":
        return color
    r, g, b = color
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum < 0.22:  # keep silhouettes dark
        acc = theme["sky_top"]
        return (float(r * 0.5 + acc[0] * 0.5), float(g * 0.5 + acc[1] * 0.5), float(b * 0.5 + acc[2] * 0.5))
    # Warm accents take the theme's accent hue; cool/dark backdrop colours take the horizon hue.
    acc = theme["accent"]
    if lum > 0.45:
        k = 0.72
        return (
            float(color[0] * (1 - k) + acc[0] * k),
            float(color[1] * (1 - k) + acc[1] * k),
            float(color[2] * (1 - k) + acc[2] * k),
        )
    hor = theme["sky_horizon"]
    k = 0.55
    return (float(color[0] * (1 - k) + hor[0] * k), float(color[1] * (1 - k) + hor[1] * k), float(color[2] * (1 - k) + hor[2] * k))


def _offline_pareidolia(prompt: str, seed: int) -> dict[str, Any]:
    from genesis_llm.pareidolia_court import default_torii_pareidolia_genome

    base = default_torii_pareidolia_genome()
    g = {
        "title": base.title,
        "sky_top": base.sky_top,
        "sky_horizon": base.sky_horizon,
        "ground_color": base.ground_color,
        "horizon_y": base.horizon_y,
        "light_dir_2d": base.light_dir_2d,
        "num_strokes": base.num_strokes,
        "residual_strokes": base.residual_strokes,
        "saboteur_chaos": base.saboteur_chaos,
        "subjects": [s.__dict__.copy() for s in base.subjects],
    }
    theme_name = detect_theme(prompt)
    theme = _THEMES[theme_name]
    if theme_name != "default":
        g["sky_top"] = theme["sky_top"]
        g["sky_horizon"] = theme["sky_horizon"]
        g["ground_color"] = theme["ground"]
        for s in g["subjects"]:
            s["color"] = _tint_subject_color(tuple(s["color"]), theme, theme_name)
            if s["name"] == "sun" and theme_name == "night":
                s["color"] = (0.93, 0.96, 1.0)
            if s["name"] == "sun" and theme_name == "emerald":
                s["color"] = (0.99, 0.95, 0.72)
    if any(w in (prompt or "").lower() for w in ("fine", "detail", "sharp", "دقة", "تفاصيل", "حاد")):
        g["residual_strokes"] = 84
        g["num_strokes"] = 176
    rng = np.random.default_rng(seed + 202)
    g["horizon_y"] = float(np.clip(g["horizon_y"] + rng.uniform(-0.025, 0.025), 0.3, 0.8))
    if prompt:
        g["title"] = prompt[:100]
    return validate_pareidolia_genome(g)


def _offline_morph(prompt: str, seed: int) -> dict[str, Any]:
    from genesis_llm.physical_emergence import MorphogenDNA

    p = (prompt or "").lower()
    preset = "coral"
    if any(w in p for w in ("cell", "mitosis", "خلايا", "خلية", "انقسام")):
        preset = "mitosis"
    elif any(w in p for w in ("labyrinth", "maze", "متاهة", "دهليز")):
        preset = "labyrinth"
    elif any(w in p for w in ("spot", "polka", "بقع", "نقاط")):
        preset = "spots"
    elif any(w in p for w in ("worm", "stripes", "دود", "خطوط", "تجاعيد")):
        preset = "worms"
    f0, f1, k0, k1 = MORPH_PRESETS[preset]
    dna = {
        "title": prompt[:80] if prompt else f"Gray-Scott {preset} bloom",
        "size": MorphogenDNA.size,
        "steps": MorphogenDNA.steps,
        "feed_center": f0,
        "feed_edge": f1,
        "kill_center": k0,
        "kill_edge": k1,
        "seed_points": MorphogenDNA.__dataclass_fields__["seed_points"].default_factory(),
    }
    if not prompt:
        dna["title"] = MorphogenDNA.title
    return validate_morph_dna(dna)


def _offline_sand(prompt: str, seed: int) -> list[dict[str, Any]]:
    from genesis_llm.physical_emergence import default_desert_sand_symphony

    cmds = [asdict(c) for c in default_desert_sand_symphony()]
    theme_name = detect_theme(prompt)
    theme = _THEMES[theme_name]
    if theme_name != "default":
        acc = theme["accent"]
        hor = theme["sky_horizon"]
        n = len(cmds)
        for i, c in enumerate(cmds):
            t = i / max(1, n - 1)
            base_role = 0.25 + 0.75 * t  # deeper layers darker, late layers lighter
            layer_col = [int(np.clip(255 * (1 - base_role) * theme["sky_top"][k] * 3.0 + 255 * base_role * (0.55 * hor[k] + 0.45 * acc[k]), 0, 255)) for k in range(3)]
            c["color"] = layer_col
    return validate_sand_commands(cmds)


def _offline_fourier(prompt: str, seed: int) -> dict[str, Any]:
    theme_name = detect_theme(prompt)
    p1, p2 = _THEMES[theme_name]["fourier"]
    return {
        "palette": [list(p1), list(p2)],
        "max_k": 44,
        "radial_rings": 8,
        "prompt": prompt,
        "theme": theme_name,
    }


def _offline_meta(paradigm: str, prompt: str, seed: int) -> Any:
    if paradigm == "string_art":
        return {"scene": "owl-sphinx", "prompt": prompt, "seed": seed}
    if paradigm == "logit_quadtree":
        return {"scene": "sunset-lighthouse", "prompt": prompt, "seed": seed}
    raise ValueError(f"Unknown paradigm {paradigm}")


def offline_genome(paradigm: str, prompt: str, seed: int) -> Any:
    if paradigm == "causal_4d":
        return _offline_causal(prompt, seed)
    if paradigm == "pareidolia":
        return _offline_pareidolia(prompt, seed)
    if paradigm == "morphogenesis":
        return _offline_morph(prompt, seed)
    if paradigm == "falling_sand":
        return _offline_sand(prompt, seed)
    if paradigm == "fourier":
        return _offline_fourier(prompt, seed)
    return _offline_meta(paradigm, prompt, seed)


# --------------------------------------------------------------------------- #
# Optional API backends (strict-JSON edits of the offline blueprint)
# --------------------------------------------------------------------------- #
_SYSTEM = (
    "You are the art-director of Genesis-LLM, a procedural non-pixel renderer. "
    "You receive a BLUEPRINT JSON and a user scene description. "
    "Return ONLY a valid JSON object with the same keys/structure as the blueprint, "
    "edited to match the scene. Keep all numeric fields inside the ranges shown by the "
    "blueprint values. Do not add commentary."
)


def _api_edit(oracle: Any, prompt: str, blueprint: Any) -> Any:
    import json

    user = (
        f"Scene description: {prompt or 'surprise me with a dramatic procedural scene'}\n"
        f"BLUEPRINT:\n{json.dumps(blueprint, ensure_ascii=False)}"
    )
    data = oracle.generate_json(_SYSTEM, user)
    if not isinstance(data, dict):
        raise GenomeValidationError("LLM response was not a JSON object")
    return data


def validate_fourier_blueprint(data: dict[str, Any] | None) -> dict[str, Any]:
    src = data if isinstance(data, dict) else {}
    pal = src.get("palette")
    valid_pal = None
    if isinstance(pal, list) and len(pal) == 2 and all(isinstance(c, (list, tuple)) and len(c) == 3 for c in pal):
        valid_pal = [[max(-2.0, min(2.0, float(v))) for v in c] for c in pal]
    if valid_pal is None:
        valid_pal = [[1.25, 0.68, 0.30], [0.22, 0.60, 1.05]]
    return {
        "palette": valid_pal,
        "max_k": max(12, min(64, int(float(src.get("max_k", 44))))),
        "radial_rings": max(4, min(16, int(float(src.get("radial_rings", 8))))),
        "prompt": str(src.get("prompt", ""))[:200],
        "theme": str(src.get("theme", "default"))[:30],
    }


def _cache_read(paradigm: str, backend: str, prompt: str, seed: int) -> Any | None:
    import hashlib
    import json
    import os
    from pathlib import Path

    cache_dir = Path(os.environ.get("GENESIS_CACHE_DIR", ".genesis_cache"))
    digest = hashlib.sha1(f"{prompt}\0{seed}".encode("utf-8")).hexdigest()[:12]
    path = cache_dir / f"{paradigm}_{backend}_{seed}_{digest}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _cache_write(paradigm: str, backend: str, prompt: str, seed: int, genome: Any) -> None:
    import hashlib
    import json
    import os
    from pathlib import Path

    cache_dir = Path(os.environ.get("GENESIS_CACHE_DIR", ".genesis_cache"))
    digest = hashlib.sha1(f"{prompt}\0{seed}".encode("utf-8")).hexdigest()[:12]
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{paradigm}_{backend}_{seed}_{digest}.json"
        path.write_text(json.dumps(genome, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def author_genome(paradigm: str, prompt: str = "", backend: str = "offline", seed: int = 42) -> AuthorResult:
    """Author a validated genome for ``paradigm`` using the requested backend.

    API results are cached on disk (``GENESIS_CACHE_DIR``, default ``.genesis_cache``)
    so re-renders are deterministic and free of extra model calls.
    """
    if paradigm not in PARADIGMS:
        raise ValueError(f"Unknown paradigm '{paradigm}'. Expected one of {PARADIGMS}")
    offline = offline_genome(paradigm, prompt, seed)
    if backend == "offline":
        return AuthorResult(paradigm=paradigm, backend="offline-director", prompt=prompt, seed=seed, genome=offline)

    cached = _cache_read(paradigm, backend, prompt, seed) if paradigm != "fourier" else None
    if cached is not None:
        return AuthorResult(
            paradigm=paradigm,
            backend=f"{backend}(cache)",
            prompt=prompt,
            seed=seed,
            genome=copy.deepcopy(cached),
        )

    try:
        if backend == "openai":
            import os

            from genesis_llm.llm_client import OpenAICompatibleOracle

            oracle = OpenAICompatibleOracle(
                base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
                model=os.environ.get("GENESIS_MODEL", "llama3.1"),
            )
        elif backend == "gemini":
            from genesis_llm.llm_client import GeminiOracle

            oracle = GeminiOracle()
        else:
            raise ValueError(f"Unknown backend '{backend}'")

        edited = _api_edit(oracle, prompt, offline)
        if paradigm == "causal_4d":
            genome = validate_causal_genome(edited)
        elif paradigm == "pareidolia":
            genome = validate_pareidolia_genome(edited)
        elif paradigm == "morphogenesis":
            genome = validate_morph_dna(edited)
        elif paradigm == "falling_sand":
            genome = validate_sand_commands(edited if isinstance(edited, list) else edited.get("commands"))
        elif paradigm == "fourier":
            genome = validate_fourier_blueprint({**offline, **edited})
        else:
            genome = offline
        if paradigm != "fourier":
            _cache_write(paradigm, backend, prompt, seed, genome)
        return AuthorResult(paradigm=paradigm, backend=backend, prompt=prompt, seed=seed, genome=genome)
    except Exception as exc:  # network/key/validation failure -> deterministic fallback
        fallback = AuthorResult(
            paradigm=paradigm,
            backend="offline-director(fallback)",
            prompt=prompt,
            seed=seed,
            genome=copy.deepcopy(offline),
            meta={"fallback_reason": f"{type(exc).__name__}: {exc}"[:240]},
        )
        return fallback
