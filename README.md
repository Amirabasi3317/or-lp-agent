# OR Agent — ایجنت مدل‌سازی مسائل بهینه‌سازی خطی (LP)

هر یک از ۳ رویکرد ایجنت در پوشه مجزای خودش با فایل‌های تنظیمات، نیازمندی‌ها و اسکریپت اجرای مستقل قرار دارد و همه از هسته منطقی مشترک (`core/`) استفاده می‌کنند.

## ساختار پوشه‌ها

```text
OR agent/
├── agnostic_agent/                 # پوشه نسخه ۱: ایجنت مستقل از مدل (قابل تغییر هسته با .env)
│   ├── agent.py
│   ├── config.py
│   ├── llm_client.py
│   ├── run.py
│   ├── .env.example
│   ├── requirements.txt
│   └── README.md
├── antigravity_sdk_agent/          # پوشه نسخه ۲: ایجنت با Antigravity Python SDK
│   ├── agent.py
│   ├── run.py
│   ├── .env.example
│   ├── requirements.txt
│   └── README.md
├── antigravity_skill/              # پوشه نسخه ۳: Skill اختصاصی چت Antigravity
│   ├── SKILL.md
│   └── README.md
├── .agents/skills/lp-modeler/      # مسیر استاندارد شناسایی خودکار Skill توسط Antigravity
│   └── SKILL.md
├── core/                           # هسته مشترک (اسکیما، پرامپت، اعتبارسنج، فرمت‌کننده)
├── examples/                       # مسائل نمونه مشترک
└── main.py                         # منوی کلی برای اجرای نسخه ۱ یا ۲ از ریشه پروژه
```

## اجرای سریع هر نسخه
- **نسخه ۱ (مستقل از مدل):** راهنما در [agnostic_agent/README.md](file:///D:/Codes/Anti/OR%20agent/agnostic_agent/README.md)
- **نسخه ۲ (Antigravity SDK):** راهنما در [antigravity_sdk_agent/README.md](file:///D:/Codes/Anti/OR%20agent/antigravity_sdk_agent/README.md)
- **نسخه ۳ (Skill داخل Antigravity):** راهنما در [antigravity_skill/README.md](file:///D:/Codes/Anti/OR%20agent/antigravity_skill/README.md)
- **منوی کلی:** `python main.py`
