"""Builds a clean local HTML visual gallery for all generated Genesis-LLM outputs."""

from __future__ import annotations

import json
from pathlib import Path


CARDS = [
    {
        "title": "1. التصوير السببي رباعي الأبعاد (4D Causal Simulation)",
        "subtitle": "Acts I–IV: Raw Geometry -> 85 Years Erosion -> Monsoon -> Optical Shutter",
        "img": "01_causal_4d_final.png",
        "strip": "01_causal_4d_timeline.png",
        "video": "01_causal_4d_timelapse.mp4",
        "desc": "بدلاً من رسم بيكسلات ثابتة، كتب النموذج اللغوي قصة سببية من 4 فصول (بناء هندسي -> تآكل وطحالب وصدأ -> عاصفة مطرية وبرك وانعكاسات -> أشعة ضوء حجمية وعدسة سينمائية) مع فيلم تسارع زمني عبر 100 عام.",
    },
    {
        "title": "2. الباريدوليا المتجهية بمنحنيات بيزييه (Quadratic Bézier Splatting + SVG)",
        "subtitle": "Random Bézier Chaos -> Closed-Loop Residual Spawning -> 1200x800 PNG, Video & Animated SVG",
        "img": "02_pareidolia_torii_final.png",
        "strip": "02_pareidolia_evolution.png",
        "video": "02_pareidolia_bezier_film.mp4",
        "svg": "02_pareidolia_torii.svg",
        "anim_svg": "02_pareidolia_torii_animated.svg",
        "desc": "تبدأ اللوحة من فوضى منحنيات بيزييه التربيعية، ثم يحقن الناقد المغلق منحنيات إضافية تلقائياً عند أعلى نقاط الخطأ، مع فيلم ولادة اللوحة وحركتها وملفات SVG متجهية ثابتة ومتحركة.",
    },
    {
        "title": "3. التصوير المقطعي اللغوي وفن الخيوط (Radon CT-Scan & 280-Pin String Art)",
        "subtitle": "1D Angular Sinogram -> Inverse Radon -> 1D Pin Sequence",
        "img": "03_string_art_owl.png",
        "strip": "03_radon_tomography_panel.png",
        "video": "03_string_art_loom.mp4",
        "desc": "استبدال الإحداثيات ثنائية الأبعاد بإسقاطات أشعة مقطعية أحادية البعد (90 زاوية) ثم نسج الصورة عبر تسلسل خيط واحد متصل يمر على 280 مسماراً مع فيديو الغزل الحي.",
    },
    {
        "title": "4A. التشكل البيولوجي (Morphogenetic DNA / Reaction-Diffusion)",
        "subtitle": "Chemical Interaction Equations -> 3D Relief Specular Lighting",
        "img": "04a_morphogenesis_coral.png",
        "strip": None,
        "video": "04a_morphogenesis_growth.mp4",
        "desc": "النموذج اللغوي لا يرسم الشكل، بل يكتب الحمض النووي الكيميائي (معادلات Gray-Scott)، فتتكاثر الأنماط وتنمو عضوياً كشعاب مرجانية ثلاثية الأبعاد.",
    },
    {
        "title": "4B. سيمفونية قمع الرمل أحادي البُعد (1D Falling-Sand Nozzle)",
        "subtitle": "1D Time-Series Nozzle Stream -> Gravity & Avalanche Physics",
        "img": "04b_falling_sand_desert.png",
        "strip": None,
        "video": "04b_falling_sand_symphony.mp4",
        "desc": "تدفق أوامر زمنية أحادي البُعد يتحكم في حركة قمع رمل يساراً ويميناً، وتبني الجاذبية والانهيارات الرملية طبقات الكثبان الصحراوية.",
    },
    {
        "title": "4C. الرسم بنطاق الترددات وموجات فورييه (Fourier Wave Synthesis)",
        "subtitle": "Global Low-to-High Frequency Harmonics & Phase Velocity",
        "img": "04c_fourier_eclipse.png",
        "strip": "04c_fourier_progression.png",
        "video": "04c_fourier_eclipse_pulse.mp4",
        "desc": "كل توكن يضيف موجة تردد عالمية تؤثر في اللوحة بأكملها دفعة واحدة، بدءاً من الإضاءة الكلية وحتى التفاصيل الدقيقة ونبض الطور الحي.",
    },
    {
        "title": "5. الشجرة الرباعية لإنتروبيا الـ Logits (Logit-Entropy Quadtree)",
        "subtitle": "Softmax Probability Mixtures & Model Uncertainty Heatmap",
        "img": "05_logit_quadtree_painting.png",
        "strip": "05_logit_quadtree_analysis.png",
        "desc": "استخلاص توزيع الاحتمالات الخام (Logits) دون توليد نص! المناطق التي يرتاب فيها النموذج عند الحواف والانعكاسات ترتفع إنتروبيتها فتُقسَّم تلقائياً لدقة أعلى، مع خريطة الشك الاحتمالي.",
    },
    {
        "title": "6. تطبيق حي: قط برتقالي يأكل (3D Articulated SDF Cinema)",
        "subtitle": "Static Room G-Buffer + Dynamic Bounding-Culled 3D Cat Raymarching",
        "img": "06_cat_keyposes.png",
        "strip": None,
        "video": "06_cat_eating.mp4",
        "desc": "تحريك كائن ثلاثي الأبعاد مفصلي بالكامل عبر الـ SDF: انحناء الرأس نحو الوعاء، فتح الفك والمضغ، غمضة العين السعيدة، وحركة الذيل وسط أشعة شمس الغرفة الدافئة.",
    },
]


def generate_gallery_html(out_dir: Path) -> Path:
    """Create a self-contained dark gallery page referencing generated PNGs."""
    manifest_path = out_dir / "manifest.json"
    available = set()
    authors: dict[str, dict] = {}
    params: dict = {}
    timings: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(manifest.get("artifacts"), dict):
            artifacts = manifest["artifacts"]
            authors = manifest.get("authors", {})
            params = manifest.get("params", {})
            timings = manifest.get("timings_sec", {})
        else:  # legacy flat manifest
            artifacts = manifest
        available = {Path(v).name for v in artifacts.values() if isinstance(v, str)}
    else:
        available = {p.name for p in out_dir.iterdir() if p.is_file()}

    meta_html = ""
    if authors or params:
        backend_list = sorted({str(v.get("backend", "")) for v in authors.values() if isinstance(v, dict)})
        bits = []
        if params.get("scene"):
            bits.append(f"المشهد: {params['scene']}")
        if backend_list:
            bits.append("المحرك: " + " / ".join(b for b in backend_list if b))
        if params.get("seed") is not None:
            bits.append(f"البذرة: {params['seed']}")
        if timings:
            total = sum(float(v) for v in timings.values())
            bits.append(f"زمن التوليد: {total:.1f}s")
        if bits:
            meta_html = '<p class="meta-line">' + " &nbsp;•&nbsp; ".join(bits) + "</p>"

    metrics_html = ""
    metrics_path = out_dir / "quality_metrics.json"
    if metrics_path.exists():
        try:
            qm = json.loads(metrics_path.read_text(encoding="utf-8"))
            rows = []
            for name, m in qm.items():
                rows.append(
                    "<tr>"
                    f"<td>{name}</td>"
                    f"<td>{int(m.get('width', 0))}×{int(m.get('height', 0))}</td>"
                    f"<td>{m.get('sharpness', 0):.1f}</td>"
                    f"<td>{m.get('rms_contrast', 0):.1f}</td>"
                    f"<td>{m.get('colorfulness', 0):.1f}</td>"
                    f"<td>{m.get('entropy', 0):.2f}</td>"
                    f"<td>{m.get('edge_density', 0):.4f}</td>"
                    "</tr>"
                )
            if rows:
                metrics_html = (
                    '<section class="card metrics-card"><h2>مؤشرات الجودة الكمية / Quality Fingerprint</h2>'
                    "<table><thead><tr><th>الصورة</th><th>الأبعاد</th><th>الحدّة (Laplacian)</th>"
                    "<th>التباين RMS</th><th>ثراء اللون</th><th>الإنتروبيا (bits)</th><th>كثافة الحواف</th></tr></thead>"
                    f"<tbody>{''.join(rows)}</tbody></table></section>"
                )
        except Exception:
            metrics_html = ""

    cards_html: list[str] = []
    for c in CARDS:
        if c["img"] not in available:
            continue
        strip_html = ""
        if c["strip"] and c["strip"] in available:
            strip_html = (
                f'<div class="strip-wrap"><div class="label">مراحل التكوّن / Progression</div>'
                f'<img src="{c["strip"]}" alt="progression" loading="lazy"/></div>'
            )
        video_html = ""
        if c.get("video") and c["video"] in available:
            video_html = (
                f'<div class="video-wrap"><div class="label">النسخة المتحركة / Video MP4</div>'
                f'<video controls autoplay loop muted playsinline src="{c["video"]}"></video></div>'
            )
        svg_link = ""
        if c.get("svg") and c["svg"] in available:
            svg_link += f' <a class="svg-badge" href="{c["svg"]}" target="_blank">SVG ثابت ↗</a>'
        if c.get("anim_svg") and c["anim_svg"] in available:
            svg_link += f' <a class="svg-badge" href="{c["anim_svg"]}" target="_blank">SVG متحرك ↗</a>'
        cards_html.append(
            f"""
            <article class="card">
              <div class="card-head">
                <h2>{c["title"]}{svg_link}</h2>
                <p class="sub">{c["subtitle"]}</p>
                <p class="desc">{c["desc"]}</p>
              </div>
              <div class="media-grid">
                <div class="main-wrap">
                  <div class="label">النتيجة النهائية / Final Output</div>
                  <img src="{c["img"]}" alt="{c["title"]}" loading="lazy"/>
                </div>
                {video_html}
                {strip_html}
              </div>
            </article>
            """
        )

    html = f"""<!doctype html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Genesis-LLM | نماذج لغوية ترسم بطرق جديدة كلياً</title>
  <style>
    :root {{
      --bg: #0b0d12;
      --panel: #131722;
      --border: #252b3b;
      --text: #ece7df;
      --muted: #9aa3b2;
      --accent: #f0b35a;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Tahoma, sans-serif;
      background: radial-gradient(circle at top, #181d2c 0%, var(--bg) 55%);
      color: var(--text);
      padding: 32px 20px 60px;
    }}
    header {{
      max-width: 1280px;
      margin: 0 auto 36px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 20px;
    }}
    h1 {{ margin: 0 0 8px; font-size: 2rem; color: var(--accent); }}
    .lead {{ margin: 0; color: var(--muted); font-size: 1.05rem; line-height: 1.6; }}
    .container {{ max-width: 1280px; margin: 0 auto; display: grid; gap: 28px; }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px;
      box-shadow: 0 18px 45px rgba(0,0,0,0.4);
    }}
    .card-head h2 {{ margin: 0 0 4px; font-size: 1.35rem; }}
    .svg-badge {{
      display: inline-block;
      margin-inline-start: 10px;
      padding: 3px 10px;
      border-radius: 999px;
      background: rgba(240, 179, 90, 0.16);
      border: 1px solid var(--accent);
      color: var(--accent);
      font-size: 0.78rem;
      text-decoration: none;
      vertical-align: middle;
    }}
    .sub {{ margin: 0 0 10px; color: var(--accent); font-size: 0.9rem; direction: ltr; text-align: right; }}
    .desc {{ margin: 0 0 18px; color: #cfd5df; line-height: 1.65; }}
    .media-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
      align-items: start;
    }}
    .label {{ font-size: 0.85rem; color: var(--muted); margin-bottom: 8px; }}
    img, video {{
      width: 100%;
      border-radius: 10px;
      border: 1px solid var(--border);
      display: block;
      background: #080a0e;
    }}
    .meta-line {{ margin: 10px 0 0; color: var(--accent); font-size: 0.9rem; line-height: 1.8; }}
    .metrics-card h2 {{ margin: 0 0 14px; font-size: 1.15rem; }}
    .metrics-card table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; direction: ltr; text-align: right; }}
    .metrics-card th, .metrics-card td {{ border-bottom: 1px solid var(--border); padding: 7px 8px; white-space: nowrap; }}
    .metrics-card th {{ color: var(--accent); font-weight: 600; }}
    .metrics-card td:first-child {{ text-align: left; color: #cfd5df; }}
  </style>
</head>
<body>
  <header>
    <h1>Genesis-LLM — مختبر توليد الصور بطرق غير تقليدية</h1>
    <p class="lead">عرض حيّ لنماذج توليد صور لا تعتمد على البث العشوائي التقليدي للبيكسلات، بل على السببية الزمنية، الإنتروبيا الاحتمالية، الأشعة المقطعية، والفيزياء الأحادية البُعد.</p>
    {meta_html}
  </header>
  <main class="container">
    {metrics_html}
    {''.join(cards_html)}
  </main>
</body>
</html>
"""
    target = out_dir / "gallery.html"
    target.write_text(html, encoding="utf-8")
    return target
