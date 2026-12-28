# نسخه ۱: ایجنت مستقل از مدل (`agnostic_agent`)

این پوشه شامل فایل‌های اختصاصی ایجنت مستقل از مدل است که با تغییر فایل `.env` به هر مدل زبانی (`gemini-helium`، OpenRouter، Groq، AvalAI، OpenAI یا Ollama) وصل می‌شود.

## نصب و اجرا
```powershell
pip install -r agnostic_agent/requirements.txt
Copy-Item agnostic_agent/.env.example agnostic_agent/.env
python agnostic_agent/run.py --file examples/production_fa.txt
```
خروجی‌های `.md` و `.json` در پوشه `agnostic_agent/outputs/` ذخیره می‌شوند.
