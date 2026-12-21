# Genesis-LLM — نماذج لغوية ترسم بطرق غير تقليدية

**[English](README.md)** · **[العربية](README.ar.md)**

مختبر مفتوح لتجربة **5 طرق جديدة كلياً** تجعل النماذج اللغوية (LLMs) تنتج صوراً دون الحاجة لتوليد بيكسلات تقليدية أو أكواد SVG بدائية:

1. **التصوير السببي رباعي الأبعاد (`causal_4d.py`) — History-to-Pixels**
   يكتب النموذج اللغوي قصة فيزيائية زمنية من 4 فصول:
   - **الفصل الأول:** البناء الهندسي الخام (`3D SDF + Fractal Terrain`)
   - **الفصل الثاني:** التآكل عبر العقود (طحالب الشقوق، تبييض الشمس، مسارات الصدأ والمياه)
   - **الفصل الثالث:** الحدث الجوي (فيضان، أمواج مطر، رطوبة وانعكاسات)
   - **الفصل الرابع:** الغرفة المظلمة البصرية (شعاع منارة حجمي، بوكيه، Bloom، وتون ماب سينمائي ACES)

2. **الباريدوليا المتجهية بمنحنيات بيزييه (`pareidolia_court.py`)**
   تبدأ اللوحة من فوضى منحنيات بيزييه تربيعية (`Quadratic Bézier Splatting`) في 3 طبقات عمق، ثم يحقن ناقد مغلق تلقائياً `60` منحنياً إضافياً عند أعلى نقاط الخطأ البصري لإنتاج لوحة حادّة (`1200x800`) مع تصدير متجهي نقي بصيغة `SVG` (`outputs/02_pareidolia_torii.svg`).

3. **التصوير المقطعي اللغوي وفن الخيوط (`tomography_string.py`)**
   بدلاً من الإحداثيات ثنائية الأبعاد `(x, y)`، يتم وصف المشهد عبر إسقاطات أشعة مقطعية أحادية البعد (Sinogram عبر 90 زاوية) ثم إعادة بنائها بـ **تحويل رادون العكسي (Inverse Radon)** ونسجها كـ **تسلسل خيط واحد متصل على 280 مسماراً**.

4. **الفيزياء أحادية البُعد ونطاق الترددات (`physical_emergence.py`)**
   - **التشكل البيولوجي (Morphogenesis):** معادلات `Gray-Scott` تنمو عضوياً مع إضاءة ثلاثية الأبعاد.
   - **قمع الرمل المتساقط:** تدفق أوامر أحادي البُعد يتحول بجاذبية الفيزياء والانهيارات إلى طبقات كثبان صحراوية.
   - **موجات فورييه (Fourier Harmonics):** توليد الصورة من الترددات الكلية المنخفضة إلى التفاصيل الدقيقة.

5. **الشجرة الرباعية لإنتروبيا الـ Logits (`logit_quadtree.py`)**
   يستخرج توزيع الاحتمالات الخام (`top-k logprobs`) من النموذج اللغوي دون توليد نص، ويُقسّم المربعات تلقائياً حيث يرتفع **شكّ النموذج (Shannon Entropy)**، ثم يعيد بناء اللوحة بتثليث ديلوناي المتصل (`Delaunay LinearNDInterpolator`) دون مربعات متدرجة.

---

## طبقة تأليف الجينوم (LLM-Genome Layer)

بدلاً من genomes ثابتة داخل الكود، يمر كل مشهد عبر `genesis_llm/author.py`:

- `offline` (الافتراضي): مخرج فني حتمي يفهم كلمات المشهد (ليل، مطر، غابة، غروب، أحمر، بنفسجي...) ويولّد Genome متوافقاً مع البذرة `--seed`.
- `openai`: أي endpoint متوافق مع OpenAI (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `GENESIS_MODEL`) مع تخزين مؤقت على القرص في `.genesis_cache/`.
- `gemini`: عبر `GEMINI_API_KEY` (حزمة `google-genai`).
- كل مخرج يمر عبر `genesis_llm/schemas.py` للتحقق والتطبيع (قصّ القيم، رفض الأنواع الغريبة) وأي فشل شبكة/مفتاح يتحول تلقائياً إلى المخرج الحتمي دون توقف الرسم.

```bash
pip install -r requirements.txt
python run_showcase.py --scene "lighthouse in a rainy night" --backend offline --seed 42
```

## التشغيل السريع

```bash
# تشغيل جميع النماذج مع محاولة RoBERTa المحلي للـ Logits (يعمل دون اتصال عند غياب الأوزان)
python run_showcase.py

# بدون RoBERTa نهائياً
python run_showcase.py --skip-roberta

# السماح بتنزيل أوزان RoBERTa من HuggingFace
python run_showcase.py --allow-download

# توليد الفيديوهات (MP4 + Animated SVG) لكل النماذج (يدعم --skip-existing)
python run_videos.py

# الاختبارات ومقارنة المؤشرات البصرية قبل/بعد
python -m unittest discover -s tests
python compare_metrics.py outputs_baseline outputs
python compare_videos.py outputs_baseline outputs
```

تُحفظ النتائج النهائية والفيديوهات في مجلد `outputs/` مع معرض تفاعلي في `outputs/gallery.html`، وملف `manifest.json` (إصدار 2: مسارات + المحرك المستخدم + البذرة + الأزمنة)، وملف `quality_metrics.json` (الحدّة، التباين، ثراء اللون، الإنتروبيا، كثافة الحواف).
