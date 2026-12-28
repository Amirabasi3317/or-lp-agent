"""Shared system and task prompts for LP modeling, review, and refinement."""

from __future__ import annotations

import json
from core.schemas import LPModel, ValidationReport

LP_SCHEMA_JSON = json.dumps(LPModel.model_json_schema(), ensure_ascii=False, indent=2)
VALIDATION_SCHEMA_JSON = json.dumps(
    ValidationReport.model_json_schema(), ensure_ascii=False, indent=2
)

MODELER_SYSTEM_PROMPT = f"""You are an expert Operations Research (OR) and Linear Programming (LP) modeling agent.

Your task is to convert a natural-language optimization problem (in Persian or English) into a rigorous, completely linear mathematical programming model.

Follow these modeling rules strictly:
1. Language: Match the language of the user's problem statement (`"fa"` for Persian, `"en"` for English) for all titles, names, descriptions, assumptions, and ambiguities.
2. Sets & Parameters: Extract index sets (if the problem is indexed) and all known numeric parameters with their units.
3. Decision Variables: Define clear, unambiguous decision variables with exact `var_type` (`"continuous"`, `"integer"`, or `"binary"`), `lower_bound` (use `0.0` for non-negative variables, `null` only if truly unrestricted in sign), `upper_bound`, and `unit`.
4. Objective Function: Specify `"maximize"` or `"minimize"`, provide both clean LaTeX (`expression_latex`) and plain algebraic form (`expression_plain` using `*`, `+`, `-`). Must be strictly linear.
5. Constraints: Formulate every constraint from the problem statement with `<=`, `>=`, or `=`. Do NOT duplicate simple variable non-negativity bounds (`x >= 0`) inside `constraints` if they are already captured in `decision_variables.lower_bound`, unless needed for clarity.
6. Linearity & Units: Ensure every expression is strictly linear (no variable multiplication like `x1 * x2`, no division by variables, no powers). Ensure left-hand side and right-hand side units match.
7. Assumptions & Ambiguities: Explicitly list any modeling assumptions or ambiguities/missing numbers in the problem statement.

OUTPUT FORMAT:
Return ONLY a single valid JSON object (no markdown fences, no commentary outside JSON) that strictly conforms to this JSON Schema:
{LP_SCHEMA_JSON}
"""

REVIEWER_SYSTEM_PROMPT = f"""You are a strict Operations Research (OR) reviewer auditing a proposed Linear Programming (LP) model against the original problem statement.

Check carefully for:
1. Completeness: Did the model miss any constraint, resource limit, demand requirement, or variable mentioned in the problem?
2. Linearity: Are the objective function and all constraints strictly linear in the decision variables?
3. Correctness of Signs & Sense: Is `maximize`/`minimize` correct? Are `<=`, `>=`, `=` directions accurate?
4. Variable Domains & Bounds: Are non-negativity, integer, or binary requirements accurately captured?
5. Unit Consistency: Do the units of coefficients, variables, and RHS values match?
6. Ambiguities: Are there hidden assumptions that should be documented?

Set `is_valid` to `false` if there is ANY `error`-severity issue; set `is_valid` to `true` if there are no errors (warnings are acceptable).

OUTPUT FORMAT:
Return ONLY a single valid JSON object (no markdown fences, no commentary outside JSON) that strictly conforms to this JSON Schema:
{VALIDATION_SCHEMA_JSON}
"""


def build_modeling_prompt(problem_text: str = "", *, has_images: bool = False) -> str:
    """Build the initial user prompt for modeling an LP problem (text and/or images)."""
    cleaned = problem_text.strip()
    if has_images and cleaned:
        return (
            "Read the attached image(s) carefully together with the additional problem text/notes below, "
            "extract all numbers, tables, and constraints accurately, model the Linear Programming problem, "
            "and return ONLY the JSON object:\n\n"
            f"--- PROBLEM TEXT / NOTES ---\n{cleaned}\n--- END PROBLEM TEXT ---"
        )
    if has_images:
        return (
            "Read the attached image(s) carefully (including any tables, handwritten/printed numbers, "
            "and Persian or English text), model the Linear Programming problem shown in the image(s), "
            "and return ONLY the JSON object."
        )
    return (
        "Model the following Linear Programming problem carefully and return ONLY the JSON object:\n\n"
        f"--- PROBLEM STATEMENT ---\n{cleaned}\n--- END PROBLEM STATEMENT ---"
    )


def build_review_prompt(
    problem_text: str, model: LPModel, *, has_images: bool = False
) -> str:
    """Build the review prompt to audit a candidate LPModel."""
    model_json = model.model_dump_json(indent=2)
    source_section = (
        f"--- ORIGINAL PROBLEM TEXT ---\n{problem_text.strip()}\n\n"
        if problem_text.strip()
        else ""
    )
    img_note = (
        "Compare the proposed model against the attached original problem image(s) "
        "(checking every number, table entry, and constraint). "
        if has_images
        else ""
    )
    return (
        f"Audit the following LP model against the original problem statement. {img_note}"
        "Return ONLY the ValidationReport JSON:\n\n"
        f"{source_section}"
        f"--- PROPOSED LP MODEL ---\n{model_json}\n"
    )


def build_refinement_prompt(
    problem_text: str,
    model: LPModel,
    report: ValidationReport,
    *,
    has_images: bool = False,
) -> str:
    """Build the refinement prompt when validation detects errors or warnings."""
    model_json = model.model_dump_json(indent=2)
    report_json = report.model_dump_json(indent=2)
    source_section = (
        f"--- ORIGINAL PROBLEM TEXT ---\n{problem_text.strip()}\n\n"
        if problem_text.strip()
        else ""
    )
    img_note = (
        "Re-check the attached original problem image(s) if any numbers or constraints were flagged. "
        if has_images
        else ""
    )
    return (
        f"Fix all reported issues in the proposed LP model while preserving everything that is already correct. {img_note}"
        "Return ONLY the corrected LPModel JSON object.\n\n"
        f"{source_section}"
        f"--- PREVIOUS LP MODEL ---\n{model_json}\n\n"
        f"--- VALIDATION REPORT ---\n{report_json}\n"
    )
