"""Structured schemas for Linear Programming (LP) models.

Designed so that a future numerical solver (e.g., PuLP, SciPy, OR-Tools)
can directly consume `LPModel` without changing the modeling layer.
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class SetDefinition(BaseModel):
    """Index set used in the optimization model (e.g., I = products, J = plants)."""

    symbol: str = Field(..., description="Short symbol, e.g. 'I' or 'J'.")
    name: str = Field(..., description="Human-readable name of the set.")
    description: str = Field(..., description="Explanation of elements in the set.")
    elements: list[str] = Field(
        default_factory=list,
        description="Explicit elements if known from the problem statement.",
    )


class Parameter(BaseModel):
    """Known constant / input data extracted from the problem statement."""

    symbol: str = Field(..., description="Mathematical symbol, e.g. 'c_i' or 'a_{ij}'.")
    name: str = Field(..., description="Human-readable parameter name.")
    description: str = Field(..., description="Meaning of the parameter.")
    value: Optional[str] = Field(
        default=None,
        description="Numeric value or table summary if provided in the text.",
    )
    unit: Optional[str] = Field(default=None, description="Measurement unit, e.g. 'kg', '$'.")


class DecisionVariable(BaseModel):
    """Decision variable of the LP/MILP model."""

    symbol: str = Field(..., description="Symbol, e.g. 'x_1', 'x_i', 'y_{ij}'.")
    name: str = Field(..., description="Human-readable variable name.")
    description: str = Field(..., description="What this decision variable represents.")
    var_type: Literal["continuous", "integer", "binary"] = Field(
        default="continuous",
        description="Variable domain type.",
    )
    lower_bound: Optional[float] = Field(
        default=0.0,
        description="Lower bound (default 0.0 for non-negative LP variables; None if free/unrestricted).",
    )
    upper_bound: Optional[float] = Field(
        default=None,
        description="Upper bound if explicitly bounded; None if unbounded above.",
    )
    unit: Optional[str] = Field(default=None, description="Unit of the decision variable.")


class ObjectiveFunction(BaseModel):
    """Linear objective function."""

    sense: Literal["maximize", "minimize"] = Field(
        ..., description="Optimization direction: 'maximize' or 'minimize'."
    )
    expression_latex: str = Field(
        ..., description="Mathematical expression in LaTeX, e.g. '3x_1 + 5x_2'."
    )
    expression_plain: str = Field(
        ..., description="Plain algebraic expression for programmatic parsing, e.g. '3*x_1 + 5*x_2'."
    )
    description: str = Field(..., description="What the objective optimizes.")
    unit: Optional[str] = Field(default=None, description="Unit of the objective value.")


class Constraint(BaseModel):
    """Single linear constraint."""

    id: str = Field(..., description="Short identifier, e.g. 'C1', 'demand_limit'.")
    name: str = Field(..., description="Human-readable name of the constraint.")
    lhs_latex: str = Field(..., description="Left-hand side in LaTeX.")
    operator: Literal["<=", ">=", "="] = Field(..., description="Comparison operator.")
    rhs_latex: str = Field(..., description="Right-hand side in LaTeX.")
    expression_plain: str = Field(
        ...,
        description="Plain algebraic constraint, e.g. '2*x_1 + 3*x_2 <= 100'.",
    )
    quantifier: Optional[str] = Field(
        default=None,
        description="Index quantifier if indexed, e.g. 'for all i in I'.",
    )
    description: str = Field(..., description="Business/physical meaning of this constraint.")
    unit: Optional[str] = Field(default=None, description="Unit of both sides of the constraint.")


class LPModel(BaseModel):
    """Complete structured Linear Programming model."""

    title: str = Field(..., description="Short descriptive title for the LP problem.")
    language: Literal["fa", "en"] = Field(
        default="fa", description="Primary language of the problem and explanations."
    )
    problem_summary: str = Field(
        ..., description="Brief summary of the optimization problem."
    )
    decision_variables: list[DecisionVariable] = Field(..., min_length=1)
    objective: ObjectiveFunction
    constraints: list[Constraint] = Field(default_factory=list)
    sets: list[SetDefinition] = Field(default_factory=list)
    parameters: list[Parameter] = Field(default_factory=list)
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit modeling assumptions made.",
    )
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Potential ambiguities or missing data in the problem statement.",
    )


class ValidationIssue(BaseModel):
    """A single issue detected during deterministic or LLM self-validation."""

    severity: Literal["error", "warning"] = Field(..., description="Issue severity.")
    category: str = Field(
        ...,
        description="Category, e.g. 'linearity', 'bounds', 'units', 'completeness', 'syntax'.",
    )
    message: str = Field(..., description="Clear description of the issue.")
    suggestion: Optional[str] = Field(default=None, description="How to fix the issue.")


class ValidationReport(BaseModel):
    """Combined validation report for an LPModel."""

    is_valid: bool = Field(..., description="True if no blocking errors were found.")
    issues: list[ValidationIssue] = Field(default_factory=list)
    summary: str = Field(default="", description="Short summary of the validation result.")


class VariableSolution(BaseModel):
    """Optimal value and sensitivity info for a single decision variable."""

    symbol: str
    value: float
    reduced_cost: Optional[float] = Field(
        default=None,
        description="Reduced cost from HiGHS dual solution (continuous LPs only).",
    )


class ConstraintSolution(BaseModel):
    """Activity, slack, and shadow price for a single constraint."""

    id: str
    name: str
    lhs_value: float
    operator: Literal["<=", ">=", "="]
    rhs_value: float
    slack: float
    is_binding: bool
    shadow_price: Optional[float] = Field(
        default=None,
        description="Dual value / marginal price per unit increase in RHS (continuous LPs only).",
    )


class SolutionReport(BaseModel):
    """Numerical solver output and sensitivity analysis for an LPModel."""

    solver: str = Field(default="scipy-highs")
    status: Literal["optimal", "infeasible", "unbounded", "error"]
    is_milp: bool = Field(default=False)
    objective_value: Optional[float] = None
    lp_relaxation_objective: Optional[float] = Field(
        default=None,
        description="Optimal objective of the continuous LP relaxation (computed for MILPs).",
    )
    integrality_gap: Optional[float] = Field(
        default=None,
        description="Absolute gap |Z*_LP - Z*_IP| between LP relaxation and integer optimum.",
    )
    variables: list[VariableSolution] = Field(default_factory=list)
    constraints: list[ConstraintSolution] = Field(default_factory=list)
    message: str = Field(default="")


class AgentResult(BaseModel):
    """Final output returned by any LP modeling agent."""

    model: LPModel
    validation: ValidationReport
    markdown: str
    solution: Optional[SolutionReport] = None
    iterations: int = Field(default=1, ge=1)
    provider: str = Field(default="unknown")
    model_name: str = Field(default="unknown")
