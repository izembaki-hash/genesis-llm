# Genesis-LLM

**[English](README.md)** · **[العربية](README.ar.md)**

An experimental lab exploring **five non-standard ways for Large Language Models to synthesize images and animations** — bypassing conventional pixel diffusion and naive SVG prompting.

| 4D Causal SDF (`causal_4d.py`) | Radon String Art (`tomography_string.py`) |
| :---: | :---: |
| ![4D Causal Lighthouse](outputs/01_causal_4d_final.png) | ![Radon Tomography String Art Owl](outputs/03_string_art_owl.png) |
| **Gray-Scott Morphogenesis (`physical_emergence.py`)** | **Logit-Entropy Quadtree (`logit_quadtree.py`)** |
| ![Morphogenesis Coral](outputs/04a_morphogenesis_coral.png) | ![Logit Entropy Quadtree Lighthouse](outputs/05_logit_quadtree_painting.png) |

---

## Five Generative Paradigms

| # | Engine | Module | Core Mechanism | Outputs |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **4D Causal History-to-Pixels** | `genesis_llm/causal_4d.py` | 4-act physical narrative: 3D SDF + fractal terrain → weathering/moss/rust → storm/rain reflections → ACES bloom optical darkroom | PNG, timeline strip, MP4 timelapse |
| 2 | **Vector Pareidolia** | `genesis_llm/pareidolia_court.py` | Quadratic Bézier splatting across 3 depth layers + closed-loop visual critic injecting 60 refinement curves at highest-error regions | PNG, SVG, animated SVG, MP4 |
| 3 | **Tomographic String Art** | `genesis_llm/tomography_string.py` | 1D Radon sinogram projections across 90 angles → Inverse Radon reconstruction → single continuous thread over 280 pins | PNG, pin JSON, loom MP4 |
| 4 | **1D Physical Emergence** | `genesis_llm/physical_emergence.py` | Gray-Scott reaction-diffusion coral, 1D falling-sand dune avalanches, and low-to-high Fourier harmonic synthesis | PNG, progression strips, MP4 |
| 5 | **Logit-Entropy Quadtree** | `genesis_llm/logit_quadtree.py` | Extracts top-k logprobs / Shannon entropy (optional local RoBERTa oracle) to recursively split uncertain regions + Delaunay interpolation | Painting PNG, entropy analysis PNG |

---

## LLM-Genome Authoring Layer (`genesis_llm/author.py`)

Every scene flows through a validated schema (`genesis_llm/schemas.py`) that clamps and sanitizes parameters, with deterministic fallback if any external API key is absent or unreachable:

- `offline` *(default)*: Deterministic keyword- and seed-aware art director (`--seed 42`).
- `openai`: Any OpenAI-compatible endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `GENESIS_MODEL`) with disk caching in `.genesis_cache/`.
- `gemini`: Via `GEMINI_API_KEY` (`google-genai`).

---

## Quick Start

```bash
git clone https://github.com/izembaki-hash/genesis-llm.git
cd genesis-llm
pip install -r requirements.txt

# Generate all paradigms without RoBERTa weights
python run_showcase.py --skip-roberta

# Author a specific scene deterministically
python run_showcase.py --scene "lighthouse in a rainy night" --backend offline --seed 42

# Render MP4 timelapses & animated SVGs
python run_videos.py

# Run unit tests (15/15 passing)
python -m unittest discover -s tests -v
```

Generated artifacts, interactive gallery (`outputs/gallery.html`), `manifest.json`, and quantitative image metrics (`outputs/quality_metrics.json`) live in `outputs/`.

---

## License

[Apache-2.0](LICENSE) — maintained by [@izembaki-hash](https://github.com/izembaki-hash).
