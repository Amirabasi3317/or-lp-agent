# نسخه ۲: ایجنت با Antigravity Python SDK (`antigravity_sdk_agent`)

این پوشه شامل فایل‌های اختصاصی ایجنت مبتنی بر `google-antigravity` و مدل `gemini-helium` است.

## نصب و اجرا (نیازمند Python 3.10+)
```powershell
pip install -r antigravity_sdk_agent/requirements.txt
Copy-Item antigravity_sdk_agent/.env.example antigravity_sdk_agent/.env
python antigravity_sdk_agent/run.py --file examples/transport_en.txt
```
خروجی‌های `.md` و `.json` در پوشه `antigravity_sdk_agent/outputs/` ذخیره می‌شوند.
