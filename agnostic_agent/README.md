# نسخه ۱: ایجنت مستقل از مدل (`agnostic_agent`)

این پوشه شامل فایل‌های اختصاصی ایجنت مستقل از مدل است که هم از **ورودی متن** و هم از **ورودی تصویر (PNG / JPG / WEBP)** پشتیبانی می‌کند و با تغییر فایل `.env` به هر مدل زبانی (`gemini-helium`، OpenRouter، Groq، AvalAI، OpenAI یا Ollama) وصل می‌شود.

## نصب و اجرا
```powershell
pip install -r agnostic_agent/requirements.txt
Copy-Item agnostic_agent/.env.example agnostic_agent/.env

# اجرا با فایل متنی
python agnostic_agent/run.py --file examples/production_fa.txt

# اجرا با عکس صورت مسئله (مثلاً عکس از جزوه یا کتاب)
python agnostic_agent/run.py --image path/to/problem.png

# اجرا با چند عکس + توضیح تکمیلی
python agnostic_agent/run.py --image page1.jpg --image page2.jpg --note "متغیرها را صحیح در نظر بگیر"
```
خروجی‌های `.md` و `.json` در پوشه `agnostic_agent/outputs/` ذخیره می‌شوند.
