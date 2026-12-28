# OR Agent — ایجنت هوشمند مدل‌سازی مسائل بهینه‌سازی خطی (Linear Programming)

این پروژه یک معماری ماژولار برای ساخت **ایجنت هوش مصنوعی مدل‌سازی مسائل برنامه‌ریزی خطی (LP)** است.  
ایجنت صورت مسئله بهینه‌سازی را به زبان طبیعی (**فارسی یا انگلیسی**) می‌گیرد و آن را به صورت ساختاریافته و مرحله‌به‌مرحله به مدل ریاضی تبدیل می‌کند:

1. استخراج **مجموعه‌ها و اندیس‌ها (Sets)** و **پارامترها (Parameters)**
2. تعریف دقیق **متغیرهای تصمیم (Decision Variables)** همراه با نوع (`Continuous / Integer / Binary`) و حدود (`Lower / Upper Bounds`)
3. فرمول‌بندی **تابع هدف (Objective Function — Min/Max)**
4. فرمول‌بندی تمام **محدودیت‌ها (Constraints)** همراه با توضیح و واحد هرکدام
5. **خودارزیابی و اعتبارسنجی مدل** (بررسی خطی بودن، سازگاری واحدها، جا نیفتادن محدودیت‌ها و تشخیص ابهام‌های صورت مسئله)
6. تولید خروجی هم‌زمان به دو فرمت **Markdown / LaTeX** (خوانا برای ارائه و گزارش) و **JSON ساختاریافته** (آماده اتصال مستقیم به Solver عددی مثل `PuLP` یا `SciPy` در فاز بعدی پروژه)

---

## چرا این پروژه را به ۳ روش پیاده‌سازی کردیم؟

در پروژه‌های مبتنی بر LLM، معمولاً دو چالش اصلی وجود دارد: **وابستگی به یک مدل/سرویس خاص** و **هزینه/دسترسی به API Key در مرحله تست و توسعه**.  
برای اینکه هم برای تست سریع، هم برای استفاده از اکوسیستم Google Antigravity و هم برای ارائه یک نرم‌افزار مستقل و قابل تعویض هسته آماده باشیم، پروژه را با **یک هسته منطقی مشترک (`core/`)** و **۳ رویکرد اجرایی مجزا** طراحی کردیم:

| ویژگی | روش ۱: `agnostic_agent/` (مستقل از مدل) | روش ۲: `antigravity_sdk_agent/` (Antigravity SDK) | روش ۳: `antigravity_skill/` (Skill داخل چت) |
| :--- | :--- | :--- | :--- |
| **هسته LLM** | هر مدلی (Gemini Helium، OpenAI، OpenRouter، Groq، AvalAI، DeepSeek، Ollama لوکال) | مدل‌های اکوسیستم Antigravity (پیش‌فرض: `gemini-helium`) | مدل فعال داخل محیط چت Antigravity |
| **نیاز به API Key** | بله (به‌جز حالت Ollama لوکال) | بله (`GEMINI_API_KEY`) | **خیر** (از سهمیه اکانت Antigravity استفاده می‌کند) |
| **قابل تعویض بودن هسته** | **بسیار بالا** — فقط با تغییر ۳ خط در `.env` | متوسط — وابسته به `google-antigravity` | محدود به محیط Antigravity |
| **اعتبارسنجی خودکار در کد** | بله (حلقه قطعی `validator.py` + بازبینی LLM + اصلاح) | بله (همان حلقه مشترک `core/`) | خودارزیابی گام‌به‌گام درون پرامپت |
| **کاربرد اصلی** | نسخه اصلی پروژه، توسعه مستقل و ارائه دانشگاهی | استفاده از قابلیت‌های بومی Antigravity Python SDK | تست سریع مسائل و بهبود پرامپت بدون نیاز به API Key |

---

## هسته مشترک (`core/`) چطور کار می‌کند؟

هر دو نسخه پایتونی (`agnostic_agent` و `antigravity_sdk_agent`) مستقیماً به پوشه `core/` وصل هستند؛ بنابراین هر بهبودی در منطق مدل‌سازی، پرامپت‌ها یا اعتبارسنجی به صورت خودکار روی هر دو اعمال می‌شود:

- **`core/schemas.py`**: تعریف اسکیماهای Pydantic (`LPModel`، `DecisionVariable`، `ObjectiveFunction`، `Constraint`، `ValidationReport`).
- **`core/prompts.py`**: پرامپت‌های تخصصی برای ۳ نقش: **مدل‌ساز (Modeler)**، **بازبین (Reviewer)** و **اصلاح‌کننده (Refiner)**.
- **`core/validator.py`**: اعتبارسنج قطعی (بدون نیاز به LLM) که خطاهای ساختاری مثل عبارات غیرخطی (ضرب یا تقسیم متغیرها، توان، توابع غیرخطی)، تداخل حدود متغیرها و نمادهای تکراری را شناسایی می‌کند.
- **`core/parsing.py`**: استخراج و اعتبارسنجی امن JSON از خروجی مدل‌ها.
- **`core/formatter.py`**: تبدیل `LPModel` به گزارش خوانای Markdown/LaTeX و فایل JSON.

### چرخه اجرای ایجنت در نسخه‌های پایتونی
```text
صورت مسئله (فارسی/انگلیسی)
        │
        ▼
  [۱] مدل‌سازی اولیه (LLM Modeler) ──► LPModel (JSON)
        │
        ▼
  [۲] اعتبارسنجی دوگانه:
      • اعتبارسنج قطعی (core/validator.py)
      • بازبین هوشمند (LLM Reviewer)
        │
        ├── خطا دارد؟ ──► [۳] اصلاح خودکار (Refinement) ──► برگشت به [۲] (تا max_iterations)
        │
        └── معتبر است ──► خروجی نهایی (.md + .json)
```

---

## توضیح و نحوه اجرای هر ۳ روش

### روش ۱: ایجنت مستقل از مدل (`agnostic_agent/`)
این نسخه با الگوی **Adapter / Interface** (`BaseLLMClient` در `agnostic_agent/llm_client.py`) نوشته شده است تا منطق ایجنت هیچ وابستگی مستقیمی به یک شرکت یا مدل نداشته باشد.

**نصب و اجرا:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r agnostic_agent/requirements.txt
Copy-Item agnostic_agent/.env.example agnostic_agent/.env
# کلید API را داخل agnostic_agent/.env وارد کنید
python agnostic_agent/run.py --file examples/production_fa.txt
```

**نحوه تغییر هسته LLM (بدون تغییر حتی یک خط کد):**  
کافی است متغیرهای فایل `agnostic_agent/.env` را عوض کنید:
- **Gemini Helium (پیش‌فرض):** `LLM_PROVIDER=gemini` | `LLM_MODEL=gemini-helium` | `GEMINI_API_KEY=...`
- **Gemini Native SDK (`google-genai`):** `LLM_PROVIDER=gemini_native` | `LLM_MODEL=gemini-helium`
- **سرویس‌های OpenAI-Compatible (OpenRouter، Groq، AvalAI، DeepSeek، OpenAI):**
  ```env
  LLM_PROVIDER=openai_compatible
  LLM_BASE_URL=https://openrouter.ai/api/v1
  LLM_API_KEY=your_key
  LLM_MODEL=openai/gpt-4o-mini
  ```
- **مدل لوکال با Ollama (رایگان و آفلاین):**
  ```env
  LLM_PROVIDER=ollama
  LLM_BASE_URL=http://localhost:11434/v1
  LLM_MODEL=qwen2.5:7b
  ```

---

### روش ۲: ایجنت با Antigravity Python SDK (`antigravity_sdk_agent/`)
این نسخه از پکیج رسمی `google-antigravity` و کلاس‌های `Agent` و `LocalAgentConfig` (با مدل پیش‌فرض `gemini-helium`) استفاده می‌کند و همان چرخه و پرامپت‌های `core/` را اجرا می‌نماید.

**نصب و اجرا (نیازمند Python 3.10+):**
```powershell
pip install -r antigravity_sdk_agent/requirements.txt
Copy-Item antigravity_sdk_agent/.env.example antigravity_sdk_agent/.env
# مقدار GEMINI_API_KEY را در antigravity_sdk_agent/.env قرار دهید
python antigravity_sdk_agent/run.py --file examples/transport_en.txt
```

---

### روش ۳: Skill اختصاصی داخل محیط Antigravity (`antigravity_skill/`)
این نسخه یک فایل دستورالعمل استاندارد (`SKILL.md`) است که دقیقاً همان ۶ مرحله مدل‌سازی و چک‌لیست اعتبارسنجی را پیاده می‌کند، با این تفاوت که **بدون نیاز به API Key** مستقیماً داخل محیط چت Antigravity اجرا می‌شود.

- نسخه قابل مطالعه: `antigravity_skill/SKILL.md`
- نسخه فعال برای شناسایی خودکار توسط Antigravity: `.agents/skills/lp-modeler/SKILL.md`

**نحوه استفاده:** پوشه پروژه را به عنوان Workspace در Antigravity باز کنید و صورت مسئله بهینه‌سازی خطی را در چت بنویسید.

---

## اجرای کلی از ریشه پروژه (`main.py`)

برای انتخاب تعاملی بین روش ۱ و ۲ و تست روی فایل‌های نمونه یا ورودی دلخواه:
```powershell
python main.py
```
یا اجرای مستقیم با آرگومان:
```powershell
python main.py --backend agnostic --file examples/diet_mix_fa.txt
python main.py --backend antigravity --file examples/transport_en.txt
```

---

## ساختار پوشه‌های پروژه

```text
or-lp-agent/
├── core/                           # هسته منطقی مشترک (اسکیما، پرامپت، اعتبارسنج، پارسر، فرمت‌کننده)
├── agnostic_agent/                 # روش ۱: ایجنت مستقل از مدل (قابل تغییر هسته با .env)
├── antigravity_sdk_agent/          # روش ۲: ایجنت با Antigravity Python SDK
├── antigravity_skill/              # روش ۳: Skill اختصاصی چت Antigravity
├── .agents/skills/lp-modeler/      # مسیر استاندارد شناسایی خودکار Skill توسط Antigravity
├── examples/                       # مسائل نمونه (تولید، حمل‌ونقل، ترکیب جیره با محدودیت نسبتی)
├── main.py                         # منوی کلی اجرا
├── .gitignore
└── README.md
```

---

## نقشه راه فازهای بعدی پروژه
1. **فاز ۱ (انجام شده):** طراحی هسته مدل‌سازی ساختاریافته، اعتبارسنجی خودکار و پیاده‌سازی هر ۳ رویکرد.
2. **فاز ۲ (آینده):** اتصال ماژول **Solver عددی** (مثلاً `PuLP` یا `SciPy`) به خروجی JSON (`LPModel`) برای حل واقعی مدل، تشخیص Infeasible/Unbounded و گزارش تحلیل حساسیت.
3. **فاز ۳ (آینده):** ارزیابی دقت روی مجموعه مسائل استاندارد تحقیق در عملیات و ساخت رابط کاربری وب (مثلاً با `Streamlit`).
