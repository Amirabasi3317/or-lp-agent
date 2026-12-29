"""Deterministic structural validator for LPModel objects.

Catches common modeling mistakes (non-linear terms, missing variables,
inconsistent bounds, empty expressions) before/alongside LLM self-review.
"""

from __future__ import annotations

import re
from core.schemas import LPModel, ValidationIssue, ValidationReport

_NONLINEAR_PATTERNS = [
    (re.compile(r"\*\*|\^"), "Power/exponent operator detected; LP expressions must be linear."),
    (re.compile(r"\b(sin|cos|tan|exp|log|sqrt|abs)\s*\(", re.IGNORECASE), "Nonlinear math function detected."),
]


def _check_linearity(expr: str, location: str, var_symbols: list[str]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for pattern, msg in _NONLINEAR_PATTERNS:
        if pattern.search(expr):
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="linearity",
                    message=f"{location}: {msg} Expression: `{expr}`",
                    suggestion="Rewrite the expression as a linear combination of decision variables.",
                )
            )

    # Check simple variable-by-variable multiplication or division by a variable (including parenthesized denominators)
    for v1 in var_symbols:
        escaped_v1 = re.escape(v1)
        if re.search(rf"/\s*{escaped_v1}\b", expr) or re.search(
            rf"/\s*\([^)]*\b{escaped_v1}\b[^)]*\)", expr
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="linearity",
                    message=f"{location}: Division by decision variable `{v1}` detected in `{expr}`.",
                    suggestion="Eliminate division by decision variables (e.g., multiply both sides by a positive denominator if linear).",
                )
            )
        for v2 in var_symbols:
            escaped_v2 = re.escape(v2)
            if re.search(rf"\b{escaped_v1}\s*\*\s*{escaped_v2}\b", expr):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="linearity",
                        message=f"{location}: Product of decision variables `{v1} * {v2}` detected in `{expr}`.",
                        suggestion="Linearize the product or reformulate without bilinear terms.",
                    )
                )
    return issues


def validate_lp_model(model: LPModel) -> ValidationReport:
    """Run deterministic checks on an LPModel."""
    issues: list[ValidationIssue] = []

    # 1. Duplicate variable symbols & bound consistency
    seen_vars: set[str] = set()
    var_symbols: list[str] = []
    for var in model.decision_variables:
        if var.symbol in seen_vars:
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="variables",
                    message=f"Duplicate decision variable symbol `{var.symbol}`.",
                    suggestion="Use unique symbols for each decision variable.",
                )
            )
        seen_vars.add(var.symbol)
        var_symbols.append(var.symbol)

        if (
            var.lower_bound is not None
            and var.upper_bound is not None
            and var.lower_bound > var.upper_bound
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="bounds",
                    message=f"Variable `{var.symbol}` has lower_bound ({var.lower_bound}) > upper_bound ({var.upper_bound}).",
                    suggestion="Fix the variable bounds so lower_bound <= upper_bound.",
                )
            )

        if var.var_type == "binary":
            if var.lower_bound not in (0, 0.0, None) or var.upper_bound not in (1, 1.0, None):
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        category="bounds",
                        message=f"Binary variable `{var.symbol}` should have bounds [0, 1].",
                        suggestion="Set lower_bound=0 and upper_bound=1 for binary variables.",
                    )
                )

    # 2. Objective expression checks
    if not model.objective.expression_plain.strip():
        issues.append(
            ValidationIssue(
                severity="error",
                category="objective",
                message="Objective plain expression is empty.",
                suggestion="Provide a valid linear objective expression.",
            )
        )
    else:
        issues.extend(
            _check_linearity(model.objective.expression_plain, "Objective", var_symbols)
        )

    # 3. Constraints checks
    if not model.constraints:
        issues.append(
            ValidationIssue(
                severity="warning",
                category="completeness",
                message="The model has no constraints; verify whether the problem is truly unconstrained.",
                suggestion="Check the problem statement for resource, demand, or logical constraints.",
            )
        )

    seen_constraints: set[str] = set()
    for c in model.constraints:
        if c.id in seen_constraints:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="constraints",
                    message=f"Duplicate constraint ID `{c.id}`.",
                    suggestion="Assign unique IDs to each constraint.",
                )
            )
        seen_constraints.add(c.id)

        if not c.expression_plain.strip():
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="constraints",
                    message=f"Constraint `{c.id}` has an empty plain expression.",
                    suggestion="Provide a valid algebraic expression for this constraint.",
                )
            )
        else:
            if ";" in c.expression_plain or "\n" in c.expression_plain:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="syntax",
                        message=f"Constraint `{c.id}` packs multiple constraints into one `expression_plain` using `;` or newline: `{c.expression_plain}`",
                        suggestion="Split each constraint into its own separate `Constraint` object with a single inequality/equality.",
                    )
                )
            ops = re.findall(r"<=|>=|==|=", c.expression_plain)
            if len(ops) == 0:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="syntax",
                        message=f"Constraint `{c.id}` is missing a comparison operator (`<=`, `>=`, or `=`) in `expression_plain`: `{c.expression_plain}`",
                        suggestion="Include a valid comparison operator (`<=`, `>=`, or `=`) in `expression_plain`.",
                    )
                )
            elif len(ops) > 1:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="syntax",
                        message=f"Constraint `{c.id}` contains multiple comparison operators ({ops}) in one `expression_plain`: `{c.expression_plain}`",
                        suggestion="Split chained or compound inequalities (e.g., `0 <= x <= 10`) into separate atomic constraints.",
                    )
                )
            issues.extend(
                _check_linearity(c.expression_plain, f"Constraint {c.id}", var_symbols)
            )

    has_errors = any(issue.severity == "error" for issue in issues)
    summary = (
        "Deterministic checks passed with no errors."
        if not has_errors
        else f"Deterministic checks found {sum(1 for i in issues if i.severity == 'error')} error(s)."
    )
    return ValidationReport(is_valid=not has_errors, issues=issues, summary=summary)


def merge_validation_reports(
    deterministic: ValidationReport, llm_review: ValidationReport
) -> ValidationReport:
    """Combine deterministic and LLM validation reports into a single report."""
    combined_issues = [*deterministic.issues, *llm_review.issues]
    is_valid = deterministic.is_valid and llm_review.is_valid
    summaries = [s for s in (deterministic.summary, llm_review.summary) if s]
    return ValidationReport(
        is_valid=is_valid,
        issues=combined_issues,
        summary=" | ".join(summaries),
    )
