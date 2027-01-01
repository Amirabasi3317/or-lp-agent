# مخازن گیت‌هاب برای دیتاست و بنچمارک مسائل بهینه‌سازی خطی (LP / MILP)

مخازن متن‌باز و معتبر گیت‌هاب که صورت‌مسئله‌های بهینه‌سازی به زبان طبیعی (همراه با مدل/پاسخ مرجع) برای تست و ارزیابی **OR LP Agent** دارند:

| مخزن | لینک GitHub | محتوا و کاربرد | فرمت |
| :--- | :--- | :--- | :--- |
| **NL4Opt Competition** | https://github.com/nl4opt/nl4opt-competition | استانداردترین دیتاست تبدیل زبان طبیعی به مدل LP (صدها مسئله همراه با موجودیت‌ها و مدل مرجع) | JSON / Text |
| **ORLM (IndustryOR)** | https://github.com/Cardinal-Operations/ORLM | دیتاست صنعتی واقعی **IndustryOR** و چارچوب ارزیابی مدل‌های زبانی برای بهینه‌سازی | JSON / Python |
| **OptiMUS** | https://github.com/teshnizi/OptiMUS | مسائل LP و MILP در مقیاس بزرگ با توضیحات متنی و کد حل عددی | JSON / Python |
| **LLMOPT** | https://github.com/antgroup/LLMOPT | گردآوری چند بنچمارک استاندارد (NL4Opt، ComplexOR، IndustryOR و...) | JSON / Python |
| **ORLoopBench (solver-in-the-loop)** | https://github.com/agentic-or-benchmark/solver-in-the-loop | بنچمارک مخصوص حلقه اعتبارسنجی، دیباگ `Infeasible` و اصلاح مدل با Solver | JSON / MPS |
| **ORQA** | https://github.com/nl4opt/ORQA | ارزیابی استدلال مدل‌های زبانی در مسائل تحقیق در عملیات | JSON |
| **Awesome-LLM4OR** | https://github.com/jzyKevin/Awesome-LLM4OR | فهرست جامع مقالات، دیتاست‌ها (ComplexOR، IndustryOR، ...) و ابزارهای LLM برای OR | Markdown |
| **Awesome-LLM4Opt** | https://github.com/BeinuoYang/Awesome-LLM4Opt | فهرست جامع بنچمارک‌ها و دیتاست‌های بهینه‌سازی ریاضی | Markdown |

## پیشنهاد برای تست مرحله بعد
1. **تست سریع و دقیق مدل‌سازی + Solver:** شروع با نمونه‌های **NL4Opt** (صورت‌مسئله‌های کوتاه و ساختاریافته، مشابه فصل ۲ Taha).
2. **تست مسائل صنعتی سخت‌تر:** نمونه‌های **IndustryOR** و **ComplexOR** (از `Cardinal-Operations/ORLM` یا `antgroup/LLMOPT`).
3. **تست حلقه اصلاح Solver-in-the-loop:** مسائل دارای خطای `Infeasible` از **ORLoopBench**.
