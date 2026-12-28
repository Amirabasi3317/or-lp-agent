# نسخه ۱: ایجنت مستقل از مدل (`agnostic_agent`)

این پوشه شامل فایل‌های اختصاصی ایجنت مستقل از مدل است که از **ورودی متن و تصویر (PNG / JPG / WEBP)** و همچنین **سوییچ خودکار بین چند API رایگان (Auto-Fallback)** پشتیبانی می‌کند.

## نصب و اجرا
```powershell
pip install -r agnostic_agent/requirements.txt
Copy-Item agnostic_agent/.env.example agnostic_agent/.env

# (اختیاری) فعال‌سازی سوییچ خودکار بین چند API مختلف
Copy-Item agnostic_agent/providers.example.json agnostic_agent/providers.json

# اجرا با فایل متنی
python agnostic_agent/run.py --file examples/production_fa.txt

# اجرا با عکس صورت مسئله (مثلاً عکس از جزوه یا کتاب)
python agnostic_agent/run.py --image path/to/problem.png

# اجرا با چند عکس + توضیح تکمیلی
python agnostic_agent/run.py --image page1.jpg --image page2.jpg --note "متغیرها را صحیح در نظر بگیر"
```
خروجی‌های `.md` و `.json` در پوشه `agnostic_agent/outputs/` ذخیره می‌شوند.
