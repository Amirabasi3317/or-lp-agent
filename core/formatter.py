"""Formatters to render an LPModel into clean Markdown/LaTeX or JSON."""

from __future__ import annotations

from core.schemas import LPModel, SolutionReport, ValidationReport


def format_lp_json(model: LPModel) -> str:
    """Serialize an LPModel to pretty UTF-8 JSON (ready for downstream solvers)."""
    return model.model_dump_json(indent=2)


def _format_bounds(var_type: str, lb: float | None, ub: float | None) -> str:
    if var_type == "binary":
        return r"\in \{0, 1\}"
    domain = r"\in \mathbb{Z}" if var_type == "integer" else r"\in \mathbb{R}"
    if lb is not None and ub is not None:
        return f"{lb:g} \\le \\cdot \\le {ub:g},\\; {domain}"
    if lb is not None:
        if lb == 0:
            return f"\\ge 0,\\; {domain}"
        return f"\\ge {lb:g},\\; {domain}"
    if ub is not None:
        return f"\\le {ub:g},\\; {domain}"
    return f"\\text{{free}},\\; {domain}"


def format_lp_markdown(
    model: LPModel,
    validation: ValidationReport | None = None,
    solution: SolutionReport | None = None,
) -> str:
    """Render an LPModel (and optional ValidationReport) as readable Markdown + LaTeX."""
    is_fa = model.language == "fa"
    lines: list[str] = [f"# {model.title}", "", model.problem_summary, ""]

    # Sets
    if model.sets:
        lines.append("## ۱. مجموعه‌ها و اندیس‌ها (Sets)" if is_fa else "## 1. Sets & Indices")
        for s in model.sets:
            elem_str = f" — `{{{', '.join(s.elements)}}}`" if s.elements else ""
            lines.append(f"- **${s.symbol}$ ({s.name})**: {s.description}{elem_str}")
        lines.append("")

    # Parameters
    if model.parameters:
        lines.append("## ۲. پارامترها (Parameters)" if is_fa else "## 2. Parameters")
        for p in model.parameters:
            val_part = f" = `{p.value}`" if p.value else ""
            unit_part = f" ({p.unit})" if p.unit else ""
            lines.append(f"- **${p.symbol}$ ({p.name})**{val_part}{unit_part}: {p.description}")
        lines.append("")

    # Decision Variables
    lines.append(
        "## ۳. متغیرهای تصمیم (Decision Variables)"
        if is_fa
        else "## 3. Decision Variables"
    )
    for v in model.decision_variables:
        bounds_tex = _format_bounds(v.var_type, v.lower_bound, v.upper_bound)
        unit_part = f" [{v.unit}]" if v.unit else ""
        lines.append(
            f"- **${v.symbol}$ ({v.name})**{unit_part}: {v.description} "
            f"(${v.symbol} {bounds_tex}$)"
        )
    lines.append("")

    # Objective Function
    lines.append(
        "## ۴. تابع هدف (Objective Function)" if is_fa else "## 4. Objective Function"
    )
    sense_tex = r"\max" if model.objective.sense == "maximize" else r"\min"
    lines.append(f"$$\n{sense_tex}\\; Z = {model.objective.expression_latex}\n$$")
    unit_part = f" ({model.objective.unit})" if model.objective.unit else ""
    lines.append(f"> {model.objective.description}{unit_part}")
    lines.append("")

    # Constraints
    lines.append("## ۵. محدودیت‌ها (Constraints)" if is_fa else "## 5. Constraints")
    if model.constraints:
        op_map = {"<=": r"\le", ">=": r"\ge", "=": "="}
        for c in model.constraints:
            op_tex = op_map.get(c.operator, c.operator)
            quant = f" \\quad \\text{{({c.quantifier})}}" if c.quantifier else ""
            lines.append(f"**{c.id} — {c.name}:** {c.description}")
            lines.append(f"$$\n{c.lhs_latex} {op_tex} {c.rhs_latex}{quant}\n$$")
    else:
        lines.append("_محدودیتی ثبت نشده است._" if is_fa else "_No constraints._")
    lines.append("")

    # Assumptions & Ambiguities
    if model.assumptions:
        lines.append("## ۶. فرضیات مدل‌سازی (Assumptions)" if is_fa else "## 6. Assumptions")
        for a in model.assumptions:
            lines.append(f"- {a}")
        lines.append("")

    if model.ambiguities:
        lines.append(
            "## ۷. ابهام‌ها و نکات قابل بررسی (Ambiguities)"
            if is_fa
            else "## 7. Ambiguities & Open Questions"
        )
        for amb in model.ambiguities:
            lines.append(f"- {amb}")
        lines.append("")

    # Validation Report
    if validation is not None:
        lines.append(
            "## ۸. گزارش اعتبارسنجی مدل (Validation)"
            if is_fa
            else "## 8. Validation Report"
        )
        status = (
            ("✅ معتبر" if validation.is_valid else "❌ نیازمند اصلاح")
            if is_fa
            else ("✅ Valid" if validation.is_valid else "❌ Needs Refinement")
        )
        lines.append(f"- **وضعیت:** {status}" if is_fa else f"- **Status:** {status}")
        if validation.summary:
            lines.append(f"- **خلاصه:** {validation.summary}" if is_fa else f"- **Summary:** {validation.summary}")
        for issue in validation.issues:
            icon = "🔴" if issue.severity == "error" else "🟡"
            sugg = f" → _{issue.suggestion}_" if issue.suggestion else ""
            lines.append(f"  - {icon} **[{issue.category}]** {issue.message}{sugg}")
        lines.append("")

    # Numerical Solution & Sensitivity Analysis
    if solution is not None:
        lines.append(
            "## ۹. حل عددی و تحلیل حساسیت (Solver Output)"
            if is_fa
            else "## 9. Numerical Solution & Sensitivity Analysis"
        )
        status_labels = {
            "optimal": ("✅ بهینه (Optimal)" if is_fa else "✅ Optimal"),
            "infeasible": ("❌ نشدنی (Infeasible)" if is_fa else "❌ Infeasible"),
            "unbounded": ("⚠️ بی‌کران (Unbounded)" if is_fa else "⚠️ Unbounded"),
            "error": ("🔴 خطای حل‌کننده (Error)" if is_fa else "🔴 Solver Error"),
        }
        lines.append(
            f"- **وضعیت:** {status_labels.get(solution.status, solution.status)} (`{solution.solver}`)"
            if is_fa
            else f"- **Status:** {status_labels.get(solution.status, solution.status)} (`{solution.solver}`)"
        )
        if solution.objective_value is not None:
            unit_part = f" {model.objective.unit}" if model.objective.unit else ""
            lines.append(
                f"- **مقدار بهینه تابع هدف ($Z^*$):** `{solution.objective_value:g}`{unit_part}"
                if is_fa
                else f"- **Optimal Objective ($Z^*$):** `{solution.objective_value:g}`{unit_part}"
            )
            if solution.is_milp and solution.lp_relaxation_objective is not None:
                gap_str = (
                    f" (`gap = {solution.integrality_gap:g}`)"
                    if solution.integrality_gap is not None
                    else ""
                )
                lines.append(
                    f"- **آزادسازی پیوسته (LP Relaxation, $Z^*_{{LP}}$):** `{solution.lp_relaxation_objective:g}`{unit_part}{gap_str}"
                    if is_fa
                    else f"- **Continuous LP Relaxation ($Z^*_{{LP}}$):** `{solution.lp_relaxation_objective:g}`{unit_part}{gap_str}"
                )
        elif solution.message:
            lines.append(
                f"- **توضیح:** {solution.message}"
                if is_fa
                else f"- **Message:** {solution.message}"
            )

        if solution.variables:
            lines.append("")
            if is_fa:
                lines.append("| متغیر | مقدار بهینه | هزینه کاهش‌یافته (Reduced Cost) |")
                lines.append("| :--- | :---: | :---: |")
            else:
                lines.append("| Variable | Optimal Value | Reduced Cost |")
                lines.append("| :--- | :---: | :---: |")
            for vs in solution.variables:
                rc = f"`{vs.reduced_cost:g}`" if vs.reduced_cost is not None else "—"
                lines.append(f"| `${vs.symbol}$` | `{vs.value:g}` | {rc} |")

        if solution.constraints:
            lines.append("")
            if is_fa:
                lines.append("| محدودیت | مقدار LHS | علامت | RHS | Slack/Surplus | فعال (Binding) | قیمت سایه‌ای (Shadow Price) |")
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            else:
                lines.append("| Constraint | LHS | Op | RHS | Slack/Surplus | Binding | Shadow Price |")
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for cs in solution.constraints:
                bind_txt = "✅" if cs.is_binding else "—"
                sp = f"`{cs.shadow_price:g}`" if cs.shadow_price is not None else "—"
                lines.append(
                    f"| `{cs.id}` | `{cs.lhs_value:g}` | `{cs.operator}` | `{cs.rhs_value:g}` | `{cs.slack:g}` | {bind_txt} | {sp} |"
                )
        lines.append("")

    return "\n".join(lines).strip() + "\n"
