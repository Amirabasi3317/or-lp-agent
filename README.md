# OR Agent — Linear Programming (LP) Modeling AI Agent

**Language:** [English](#english) | [فارسی](#فارسی)

---

<a id="english"></a>
## English

**OR Agent** is a modular AI agent framework for formulating **Linear Programming (LP)** models from natural-language problems (in **English or Persian**) as well as **problem images** (screenshots or photos of textbooks/notes).

It converts a problem statement step-by-step into a rigorous mathematical model:
1. **Sets & Parameters** extraction (with units)
2. **Decision Variables** definition (`continuous`, `integer`, `binary`, lower/upper bounds)
3. **Linear Objective Function** (`maximize` / `minimize`)
4. **Linear Constraints** (`<=`, `>=`, `=`) with descriptions and units
5. **Automated Self-Validation & Refinement** (deterministic linearity/bound checks + LLM audit)
6. **Dual Output:** human-readable **Markdown / LaTeX** and solver-ready **JSON** (`LPModel` schema, ready to connect to numerical solvers like `PuLP`, `SciPy`, or `OR-Tools`)

### Why 3 Approaches?

AI agent projects often face a trade-off between **LLM vendor lock-in**, **SDK convenience**, and **zero-cost rapid prototyping**. To get the best of all worlds without duplicating logic, all three approaches share a unified modeling methodology and schema (`core/`):

| Feature | 1. `agnostic_agent/` (Model-Agnostic) | 2. `antigravity_sdk_agent/` (Antigravity SDK) | 3. `antigravity_skill/` (Chat Skill) |
| :--- | :--- | :--- | :--- |
| **LLM Backend** | Any model (`gemini-helium`, OpenAI, OpenRouter, Groq, DeepSeek, Ollama) | Antigravity ecosystem (`gemini-helium` default) | Active model inside Antigravity Chat |
| **API Key Required** | Yes (except local Ollama) | Yes (`GEMINI_API_KEY`) | **No** (uses Antigravity account) |
| **Core Swappability** | **High** — switch via `.env` or auto-failover via `providers.json` | Medium — tied to `google-antigravity` | Tied to Antigravity environment |
| **Multimodal Input** | **Text + Images** (`PNG`, `JPG`, `WEBP`, etc.) — vision-aware failover | Text | Text + Images + PDF (via chat) |
| **Auto Validation Loop** | Yes (`core/validator.py` + LLM Reviewer + Refinement) | Yes (shared `core/` loop) | Prompt-guided self-audit |
| **Best For** | Production/academic standalone app & provider flexibility | Native Antigravity Python SDK workflows | Fast zero-key prototyping & prompt testing |

### Shared Core (`core/`) & Agent Loop

Both Python agents (`agnostic_agent/` and `antigravity_sdk_agent/`) share the exact same `core/` package:
- `core/schemas.py` — Pydantic schemas (`LPModel`, `DecisionVariable`, `ObjectiveFunction`, `Constraint`, `ValidationReport`, `SolutionReport`)
- `core/prompts.py` — Modeler, Reviewer, and Refinement prompts (text & multimodal)
- `core/validator.py` — Deterministic structural validator (catches nonlinear terms like variable products/divisions/exponents, invalid bounds, duplicate symbols, packed/chained constraints)
- `core/solver.py` — Safe AST-based LP/MILP numerical solver powered by **SciPy HiGHS** with sensitivity analysis (`Reduced Cost`, `Slack/Surplus`, `Binding`, `Shadow Price`), **continuous LP relaxation & integrality gap** for MILPs, and solver-in-the-loop feedback
- `core/media.py` — Image loader & base64/multimodal payload builder
- `core/parsing.py` — Robust JSON extraction from LLM responses
- `core/formatter.py` — Renders `LPModel` (and `SolutionReport`) to Markdown/LaTeX and JSON

```text
Problem Input (Text and/or Image)
              │
              ▼
  [1] Initial Formulation (LLM Modeler) ──► LPModel (JSON)
              │
              ▼
  [2] Dual Validation + Solver-in-the-Loop:
      • Deterministic Checks (core/validator.py)
      • Semantic Audit (LLM Reviewer)
      • Numerical Solve & Sensitivity (core/solver.py — SciPy HiGHS)
              │
              ├── Issues / Infeasible / Error? ──► [3] Auto-Refinement ──► back to [2]
              │
              └── Valid & Solved ──► Final Outputs (.md + .json + SolutionReport)
```

### Quickstart

#### Approach 1 — Model-Agnostic Agent (`agnostic_agent/`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r agnostic_agent/requirements.txt
Copy-Item agnostic_agent/.env.example agnostic_agent/.env
# Add your API key in agnostic_agent/.env

# Run with a text problem (solves numerically by default; pass --no-solve to skip)
python main.py --backend agnostic --file examples/production_fa.txt

# Run with a problem image (screenshot / photo)
python main.py --backend agnostic --image path/to/problem.png

# Run the local Web UI (RTL Persian/English, Dark/Light theme, solver & sensitivity tables)
python web_ui.py

# Run interactively
python main.py
```

**Automatic Multi-API Failover (Auto-Fallback + Cooldown):**  
To avoid rate limits (`429`) or temporary server overloads (`503`), copy `agnostic_agent/providers.example.json` to `agnostic_agent/providers.json` and list multiple free/paid providers (e.g., Gemini, Groq, OpenRouter, Ollama). When one provider fails or hits a quota limit, `FallbackLLMClient` automatically switches to the next provider (skipping text-only providers for image inputs) and puts rate-limited providers into a **60-second circuit-breaker cooldown** so consecutive requests stay fast. `providers.json` is git-ignored so keys stay local.

**Switching the LLM Core (no code changes needed):** edit `agnostic_agent/.env`:
- **Gemini (default):** `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.1-flash-lite`, `GEMINI_API_KEY=...`
- **Gemini Native SDK:** `LLM_PROVIDER=gemini_native`, `LLM_MODEL=gemini-3.1-flash-lite`
- **Any OpenAI-Compatible API (OpenAI / OpenRouter / Groq / DeepSeek):**
  ```env
  LLM_PROVIDER=openai_compatible
  LLM_BASE_URL=https://openrouter.ai/api/v1
  LLM_API_KEY=your_key
  LLM_MODEL=openai/gpt-4o-mini
  ```
- **Local Model via Ollama:**
  ```env
  LLM_PROVIDER=ollama
  LLM_BASE_URL=http://localhost:11434/v1
  LLM_MODEL=qwen2.5:7b
  ```

#### Approach 2 — Antigravity Python SDK Agent (`antigravity_sdk_agent/`)
```powershell
pip install -r antigravity_sdk_agent/requirements.txt
Copy-Item antigravity_sdk_agent/.env.example antigravity_sdk_agent/.env
python main.py --backend antigravity --file examples/transport_en.txt
```

#### Approach 3 — Antigravity Workspace Skill (`antigravity_skill/`)
Open this repository as a Workspace in Google Antigravity. The skill at `.agents/skills/lp-modeler/SKILL.md` (mirrored in `antigravity_skill/SKILL.md`) is auto-discovered and can model LP problems directly in chat without an API key.

### Project Structure

```text
or-lp-agent/
├── core/                           # Shared schemas, prompts, validator, SciPy HiGHS solver, media, parser, formatter
├── agnostic_agent/                 # Approach 1: Model-agnostic Python agent (text + image + auto-failover)
├── antigravity_sdk_agent/          # Approach 2: Google Antigravity Python SDK agent
├── antigravity_skill/              # Approach 3: Antigravity chat skill
├── .agents/skills/lp-modeler/      # Auto-discovered Antigravity skill location
├── benchmark/                      # Dataset downloader & optimal-value evaluator with progress tracking
├── examples/                       # Sample LP problems (English & Persian)
├── main.py                         # Unified interactive & CLI entry point
├── web_ui.py                       # Lightweight zero-dependency local Web UI (RTL + solver output)
├── .gitignore
└── README.md
```

### Benchmarks & Evaluation Methodology

Because mathematical formulations for a Linear Programming problem are **not unique** (variable names, equivalent algebraic rearrangements, or constraint ordering may vary), string-matching formulas is unreliable. Following standard Operations Research LLM evaluation practices, we evaluate our agent using **Execution / Optimal-Value Accuracy**:

1. The agent formulates the natural-language problem into a structured `LPModel` (with solver-in-the-loop feedback).
2. The unified numerical LP/MILP solver (`core/solver.py` — **SciPy HiGHS**) solves the formulated model to obtain the predicted optimal objective value $Z^*_{\text{pred}}$.
3. $Z^*_{\text{pred}}$ is compared against the verified ground-truth optimal objective value $Z^*_{\text{true}}$ within a relative tolerance (default: $|Z^*_{\text{pred}} - Z^*_{\text{true}}| / \max(1, |Z^*_{\text{true}}|) \le 10^{-4}$).

**Duplicate-free Incremental Tracking:**  
Every evaluated problem is recorded immediately (by its unique dataset `index`) in `benchmark/results/progress_<dataset>.json` (git-ignored):
```powershell
# Show cumulative progress without calling any LLM
python benchmark/evaluate.py --dataset nl4opt --status

# Run the next 10 untested problems without repeating earlier tests
python benchmark/evaluate.py --dataset nl4opt --limit 10 --skip-tested

# Re-run only previously failed/mismatched problems
python benchmark/evaluate.py --dataset nl4opt --limit 10 --retry-failed
```

#### Target Benchmark Datasets & Current Results
| Priority | Dataset | Split(s) | Total | Tested | Solve Rate | Label Match | Notes |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | **NL4Opt** | `nl4opt_test.jsonl` | 230 | 25 | **25/25 (100%)** | **24/25 (96.0%)** | `idx=17` has a dataset label bug (`700` vs true `1400`) → 100% mathematically correct |
| 2 | **MAMO EasyLP** | `mamo_easy_test.jsonl` | 652 | 11 | **11/11 (100%)** | **10/11 (90.9%)** | Latest 10-problem batch: **10/10 (100%)** in 1m41s |
| 2 | **MAMO ComplexLP** | `mamo_complex_test.jsonl` | 211 | 20 | 8/20 (40%) | 0/20 | Large TSP/Facility-Location problems hit free-tier `413`/token limits; solved items close to integer/unit variants (`$0.90` vs `90¢`) |
| 3 | **NLP4LP** | `nlp4lp.jsonl` | 242 | 10 | **10/10 (100%)** | **7/10 (70.0%)** | `idx=2` & `idx=3` appear to be dataset label bugs (`1400` vs `700`, `50` vs `11`); `idx=7` matches via LP relaxation (`55.56` vs integer `50`) |

> **Dual IP / LP Relaxation Reporting:** For MILP models, `core/solver.py` also computes the continuous LP relaxation ($Z^*_{\text{LP}}$) and integrality gap ($|Z^*_{\text{LP}} - Z^*_{\text{IP}}|$). `benchmark/evaluate.py` logs relaxation matches separately (`RELAX-MAT`) without inflating strict label-match accuracy.

> **Dataset Attribution:** Raw benchmark files are not committed to this repository. For unified evaluation with verified numerical ground-truth optimal values (`question`, `answer`), we use the cleaned `.jsonl` test sets published in [antgroup/LLMOPT](https://github.com/antgroup/LLMOPT) alongside citations to the original NL4Opt, MAMO, and NLP4LP benchmarks.

### Roadmap
1. **Phase 1 (Done):** Structured LP modeling core, dual validation/refinement loop, 3 agent approaches, multimodal image input, and multi-provider auto-failover.
2. **Phase 2 (Done):** Unified numerical LP/MILP solver (`core/solver.py` — **SciPy HiGHS**) with sensitivity analysis (`Reduced Cost`, `Slack/Surplus`, `Binding`, `Shadow Price`) and solver-in-the-loop feedback.
3. **Phase 3 (In Progress):** Optimal-value benchmark suite (`NL4Opt`, `MAMO`, `NLP4LP`) with incremental progress tracking (`--skip-tested` / `--retry-failed` / `--status`) and local RTL Web UI (`web_ui.py`).

---

<a id="فارسی"></a>
## فارسی

این پروژه یک معماری ماژولار برای ساخت **ایجنت هوش مصنوعی مدل‌سازی مسائل برنامه‌ریزی خطی (LP)** است.  
ایجنت صورت مسئله بهینه‌سازی را به زبان طبیعی (**فارسی یا انگلیسی**) یا به صورت **تصویر (اسکرین‌شات از کتاب یا جزوه)** می‌گیرد و آن را به صورت ساختاریافته و مرحله‌به‌مرحله به مدل ریاضی تبدیل می‌کند:

1. استخراج **مجموعه‌ها و اندیس‌ها (Sets)** و **پارامترها (Parameters)**
2. تعریف دقیق **متغیرهای تصمیم (Decision Variables)** همراه با نوع (`Continuous / Integer / Binary`) و حدود (`Lower / Upper Bounds`)
3. فرمول‌بندی **تابع هدف (Objective Function — Min/Max)**
4. فرمول‌بندی تمام **محدودیت‌ها (Constraints)** همراه با توضیح و واحد هرکدام
5. **خودارزیابی و اعتبارسنجی مدل** (بررسی خطی بودن، سازگاری واحدها، جا نیفتادن محدودیت‌ها و تشخیص ابهام‌های صورت مسئله)
6. تولید خروجی هم‌زمان به دو فرمت **Markdown / LaTeX** (خوانا برای ارائه و گزارش) و **JSON ساختاریافته** (آماده اتصال مستقیم به Solver عددی مثل `PuLP` یا `SciPy` در فاز بعدی پروژه)

### چرا این پروژه را به ۳ روش پیاده‌سازی کردیم؟

در پروژه‌های مبتنی بر LLM معمولاً دو چالش اصلی وجود دارد: **وابستگی به یک مدل/سرویس خاص** و **دسترسی به API Key در مرحله تست و توسعه**.  
برای اینکه هم امکان تست سریع، هم استفاده از اکوسیستم Google Antigravity و هم داشتن یک نرم‌افزار مستقل و قابل تعویض هسته را داشته باشیم، پروژه را با **یک هسته منطقی مشترک (`core/`)** و **۳ رویکرد مجزا** طراحی کردیم:

| ویژگی | روش ۱: `agnostic_agent/` (مستقل از مدل) | روش ۲: `antigravity_sdk_agent/` (Antigravity SDK) | روش ۳: `antigravity_skill/` (Skill داخل چت) |
| :--- | :--- | :--- | :--- |
| **هسته LLM** | هر مدلی (Gemini Helium، OpenAI، OpenRouter، Groq، AvalAI، DeepSeek، Ollama لوکال) | مدل‌های اکوسیستم Antigravity (پیش‌فرض: `gemini-helium`) | مدل فعال داخل محیط چت Antigravity |
| **نیاز به API Key** | بله (به‌جز حالت Ollama لوکال) | بله (`GEMINI_API_KEY`) | **خیر** (از سهمیه اکانت Antigravity استفاده می‌کند) |
| **قابل تعویض بودن هسته** | **بسیار بالا** — تغییر با `.env` یا سوییچ خودکار بین چند API با `providers.json` | متوسط — وابسته به `google-antigravity` | محدود به محیط Antigravity |
| **نوع ورودی** | **متن + تصویر** (`PNG`، `JPG`، `WEBP` و...) — با تشخیص هوشمند مدل‌های تصویری | متن | متن + تصویر + PDF (از طریق چت) |
| **اعتبارسنجی خودکار در کد** | بله (حلقه قطعی `validator.py` + بازبینی LLM + اصلاح) | بله (همان حلقه مشترک `core/`) | خودارزیابی گام‌به‌گام درون پرامپت |
| **کاربرد اصلی** | نسخه اصلی پروژه، توسعه مستقل و ارائه دانشگاهی | استفاده از قابلیت‌های بومی Antigravity Python SDK | تست سریع مسائل و بهبود پرامپت بدون نیاز به API Key |

### هسته مشترک (`core/`) و چرخه اجرای ایجنت

هر دو نسخه پایتونی (`agnostic_agent` و `antigravity_sdk_agent`) مستقیماً به پوشه `core/` وصل هستند؛ بنابراین هر بهبودی در منطق مدل‌سازی، پرامپت‌ها یا اعتبارسنجی به صورت خودکار روی هر دو اعمال می‌شود:

- **`core/schemas.py`**: اسکیماهای Pydantic (`LPModel`، متغیرها، تابع هدف، محدودیت‌ها، گزارش اعتبارسنجی و `SolutionReport`).
- **`core/prompts.py`**: پرامپت‌های مدل‌ساز، بازبین و اصلاح‌کننده (پشتیبانی از متن و تصویر).
- **`core/validator.py`**: اعتبارسنج قطعی برای کشف عبارات غیرخطی (ضرب/تقسیم متغیرها، توان)، تداخل حدود، نمادهای تکراری و قیود چسبیده/زنجیره‌ای.
- **`core/solver.py`**: حل‌کننده عددی LP/MILP مبتنی بر **SciPy HiGHS** همراه با تحلیل حساسیت (`Reduced Cost`، `Slack/Surplus`، `Binding`، `Shadow Price`)، محاسبه **آزادسازی پیوسته (`LP Relaxation`) و فاصله یکپارچگی** برای مسائل MILP، و حلقه بازخورد `solver-in-the-loop`.
- **`core/media.py`**: بارگذاری تصویر و تبدیل به فرمت چندرسانه‌ای (Multimodal).
- **`core/parsing.py`** و **`core/formatter.py`**: استخراج امن JSON و خروجی Markdown/LaTeX (همراه با جداول حل عددی و تحلیل حساسیت) و JSON.

### راهنمای سریع اجرا

#### روش ۱: ایجنت مستقل از مدل (`agnostic_agent/`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r agnostic_agent/requirements.txt
Copy-Item agnostic_agent/.env.example agnostic_agent/.env
# کلید API را در agnostic_agent/.env قرار دهید

# اجرا با فایل متنی (به صورت پیش‌فرض حل عددی هم انجام می‌دهد؛ برای رد کردن --no-solve بگذارید)
python main.py --backend agnostic --file examples/production_fa.txt

# اجرا با عکس صورت مسئله (مثلاً عکس از کتاب یا جزوه)
python main.py --backend agnostic --image path/to/problem.png

# اجرای رابط وب محلی (RTL فارسی/انگلیسی، تم تیره/روشن و جدول تحلیل حساسیت)
python web_ui.py

# اجرای منوی تعاملی
python main.py
```

**سوییچ خودکار بین چند API رایگان (Auto-Fallback + Cooldown):**  
برای جلوگیری از توقف ایجنت هنگام پر شدن سهمیه (`429 Rate Limit`) یا شلوغی سرور (`503`)، فایل `agnostic_agent/providers.example.json` را به `agnostic_agent/providers.json` کپی کنید و چند سرویس‌دهنده (مثل Gemini، Groq، OpenRouter، Ollama) را به ترتیب اولویت قرار دهید. ایجنت به صورت خودکار سراغ مدل بعدی می‌رود (مدل‌های متنی صرف را برای ورودی تصویر رد می‌کند) و مدل‌های `429`-خورده را به مدت **۶۰ ثانیه در Cooldown** قرار می‌دهد تا سرعت اجرا بالا بماند. فایل `providers.json` در `.gitignore` محافظت شده است.

#### روش ۲: ایجنت با Antigravity Python SDK (`antigravity_sdk_agent/`)
```powershell
pip install -r antigravity_sdk_agent/requirements.txt
Copy-Item antigravity_sdk_agent/.env.example antigravity_sdk_agent/.env
python main.py --backend antigravity --file examples/transport_en.txt
```

#### روش ۳: Skill اختصاصی داخل محیط Antigravity (`antigravity_skill/`)
پوشه پروژه را به عنوان Workspace در Antigravity باز کنید؛ فایل `.agents/skills/lp-modeler/SKILL.md` به صورت خودکار شناسایی می‌شود و می‌توانید بدون نیاز به API Key مسائل LP را مستقیم در چت مدل‌سازی کنید.

### ارزیابی و دیتاست‌های بنچمارک (Benchmarks & Evaluation)

از آنجایی که مدل‌سازی ریاضی یک مسئله بهینه‌سازی خطی **یکتا نیست** (نام متغیرها، شکل‌های جبری معادل یا ترتیب محدودیت‌ها می‌تواند متفاوت باشد)، مقایسه متنی فرمول‌ها معیار دقیقی محسوب نمی‌شود. مطابق استاندارد مقالات علمی این حوزه، از معیار **Execution / Optimal-Value Accuracy (دقت مقدار بهینه)** استفاده می‌کنیم:

1. ایجنت صورت مسئله را به مدل ساختاریافته `LPModel` تبدیل می‌کند (با حلقه اصلاح `solver-in-the-loop`).
2. مدل توسط حل‌کننده یکپارچه **`core/solver.py` (SciPy HiGHS)** حل می‌شود تا مقدار بهینه تابع هدف ($Z^*_{\text{pred}}$) به دست آید.
3. مقدار $Z^*_{\text{pred}}$ با مقدار بهینه مرجع ($Z^*_{\text{true}}$) با تلورانس نسبی $10^{-4}$ مقایسه می‌شود.

**ثبت پیشرفت و جلوگیری از تست تکراری:**  
نتیجه هر مسئله بلافاصله (بر اساس `index` یکتای آن) در فایل `benchmark/results/progress_<dataset>.json` ذخیره می‌شود:
```powershell
# مشاهده خلاصه پیشرفت بدون مصرف سهمیه API
python benchmark/evaluate.py --dataset nl4opt --status

# تست ۱۰ مسئله جدید بدون تکرار مسائل قبلی
python benchmark/evaluate.py --dataset nl4opt --limit 10 --skip-tested

# تست مجدد فقط مسائل خطادار
python benchmark/evaluate.py --dataset nl4opt --limit 10 --retry-failed
```

#### دیتاست‌های ارزیابی و نتایج فعلی
| اولویت | دیتاست | زیرمجموعه | کل | تست‌شده | Solve Rate | تطابق برچسب | نکته کلیدی |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| ۱ | **NL4Opt** | `nl4opt_test.jsonl` | ۲۳۰ | ۲۵ | **۲۵/۲۵ (۱۰۰٪)** | **۲۴/۲۵ (۹۶.۰٪)** | `idx=17` خطای برچسب دیتاست (`700` vs `1400`) ← دقت ریاضی واقعی ۱۰۰٪ |
| ۲ | **MAMO EasyLP** | `mamo_easy_test.jsonl` | ۶۵۲ | ۱۱ | **۱۱/۱۱ (۱۰۰٪)** | **۱۰/۱۱ (۹۰.۹٪)** | دسته ۱۰تایی جدید: **۱۰/۱۰ (۱۰۰٪)** در ۱ دقیقه و ۴۱ ثانیه |
| ۲ | **MAMO ComplexLP** | `mamo_complex_test.jsonl` | ۲۱۱ | ۲۰ | ۸/۲۰ (۴۰٪) | ۰/۲۰ | مسائل بزرگ TSP/مکان‌یابی (محدودیت `413` + تفاوت واحد دلار/سنت و عدد صحیح) |
| ۳ | **NLP4LP** | `nlp4lp.jsonl` | ۲۴۲ | ۱۰ | **۱۰/۱۰ (۱۰۰٪)** | **۷/۱۰ (۷۰.۰٪)** | `idx=2` و `idx=3` خطای لیبل دیتاست؛ `idx=7` با آزادسازی پیوسته (`55.56`) منطبق است |

> **گزارش دوگانه IP / LP Relaxation:** برای مسائل `MILP`، ماژول `core/solver.py` به صورت خودکار آزادسازی پیوسته ($Z^*_{\text{LP}}$) و فاصله یکپارچگی ($|Z^*_{\text{LP}} - Z^*_{\text{IP}}|$) را هم محاسبه می‌کند و `benchmark/evaluate.py` آن را جداگانه با برچسب `RELAX-MAT` ثبت می‌کند تا آمار دقت سخت‌گیرانه کاملاً شفاف بماند.

> **منبع داده‌ها (Attribution):** فایل‌های دیتاست در این مخزن کپی نمی‌شوند. برای ارزیابی یکپارچه با مقدار عددی بهینه مرجع (`question` و `answer`)، از نسخه پاکسازی‌شده `.jsonl` منتشرشده در مخزن [antgroup/LLMOPT](https://github.com/antgroup/LLMOPT) (با ارجاع به دیتاست‌های اصلی NL4Opt، MAMO و NLP4LP) استفاده می‌شود.

### نقشه راه فازهای پروژه
1. **فاز ۱ (انجام شده):** طراحی هسته مدل‌سازی، حلقه اعتبارسنجی و اصلاح خودکار، ۳ رویکرد مجزا، پشتیبانی از ورودی تصویر و `Auto-Fallback`.
2. **فاز ۲ (انجام شده):** اتصال حل‌کننده عددی یکپارچه **`core/solver.py` (SciPy HiGHS)** همراه با تحلیل حساسیت (`Reduced Cost`، `Slack/Surplus`، `Binding`، `Shadow Price`) و `solver-in-the-loop`.
3. **فاز ۳ (در حال انجام):** اجرای بنچمارک روی `NL4Opt`، `MAMO` و `NLP4LP` با ثبت پیشرفت خودکار (`--skip-tested` / `--retry-failed` / `--status`) و رابط وب محلی (`web_ui.py`).
