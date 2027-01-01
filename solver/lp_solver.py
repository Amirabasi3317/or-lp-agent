"""Safe AST-based numerical LP/MILP solver for structured `LPModel` objects using PuLP."""

from __future__ import annotations

import ast
import re
from typing import Any

import pulp
from pydantic import BaseModel, Field

from core.schemas import LPModel


class SolveResult(BaseModel):
    """Result of solving an `LPModel` numerically."""

    status: str = Field(..., description="Solver status: Optimal, Infeasible, Unbounded, Error, etc.")
    objective_value: float | None = Field(default=None, description="Optimal objective value Z*.")
    variable_values: dict[str, float] = Field(default_factory=dict)
    error: str | None = Field(default=None)


def _normalize_symbol(symbol: str) -> str:
    """Convert a variable symbol like `x_{1}` or `x_1` into a valid Python identifier."""
    cleaned = symbol.strip().replace("{", "").replace("}", "")
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", cleaned)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"v_{cleaned}"
    return cleaned


def _preprocess_expr(expr: str, symbol_map: dict[str, str]) -> str:
    """Normalize plain algebraic expressions for AST parsing."""
    s = expr.strip()
    # Replace raw symbols (longest first) with their safe identifier names
    for raw_sym in sorted(symbol_map.keys(), key=len, reverse=True):
        safe_sym = symbol_map[raw_sym]
        if raw_sym != safe_sym:
            s = s.replace(raw_sym, safe_sym)

    # Insert explicit '*' for common implicit multiplication like `2x_1` or `2(x_1 + x_2)`
    s = re.sub(r"(\d)\s*([A-Za-z_(])", r"\1*\2", s)
    s = re.sub(r"(\))\s*(\()", r"\1*\2", s)
    return s


def _eval_linear_ast(node: ast.AST, var_lookup: dict[str, pulp.LpVariable]) -> Any:
    """Safely evaluate a linear arithmetic AST into a PuLP LpAffineExpression or float."""
    if isinstance(node, ast.Expression):
        return _eval_linear_ast(node.body, var_lookup)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in var_lookup:
            raise ValueError(f"Unknown variable '{node.id}' in expression.")
        return var_lookup[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_linear_ast(node.operand, var_lookup)
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_linear_ast(node.left, var_lookup)
        right = _eval_linear_ast(node.right, var_lookup)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            if isinstance(left, (int, float)) or isinstance(right, (int, float)):
                return left * right
            raise ValueError("Nonlinear multiplication of two decision variable expressions.")
        if isinstance(node.op, ast.Div):
            if isinstance(right, (int, float)):
                if right == 0:
                    raise ValueError("Division by zero.")
                return left / right
            raise ValueError("Nonlinear division by a decision variable expression.")
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
    raise ValueError(f"Unsupported AST node in linear expression: {type(node).__name__}")


def _parse_linear_expression(
    expr: str,
    symbol_map: dict[str, str],
    var_lookup: dict[str, pulp.LpVariable],
) -> Any:
    pre = _preprocess_expr(expr, symbol_map)
    tree = ast.parse(pre, mode="eval")
    return _eval_linear_ast(tree, var_lookup)


def _split_constraint(expr: str) -> tuple[str, str, str]:
    """Split a plain constraint string into (lhs, operator, rhs)."""
    for op in ("<=", ">=", "==", "="):
        if op in expr:
            lhs, rhs = expr.split(op, 1)
            norm_op = "=" if op == "==" else op
            return lhs.strip(), norm_op, rhs.strip()
    raise ValueError(f"No comparison operator (<=, >=, =) found in constraint: '{expr}'")


def solve_lp_model(model: LPModel) -> SolveResult:
    """Convert an `LPModel` into a PuLP problem and solve it with CBC."""
    try:
        sense = (
            pulp.LpMaximize
            if model.objective.sense == "maximize"
            else pulp.LpMinimize
        )
        prob = pulp.LpProblem("OR_Agent_LP", sense)

        symbol_map: dict[str, str] = {}
        var_lookup: dict[str, pulp.LpVariable] = {}
        reverse_map: dict[str, str] = {}

        cat_map = {
            "continuous": pulp.LpContinuous,
            "integer": pulp.LpInteger,
            "binary": pulp.LpBinary,
        }

        for dv in model.decision_variables:
            safe_name = _normalize_symbol(dv.symbol)
            symbol_map[dv.symbol] = safe_name
            reverse_map[safe_name] = dv.symbol
            cat = cat_map.get(dv.var_type, pulp.LpContinuous)
            lb = 0.0 if (dv.var_type == "binary" and dv.lower_bound is None) else dv.lower_bound
            ub = 1.0 if (dv.var_type == "binary" and dv.upper_bound is None) else dv.upper_bound
            if hasattr(prob, "add_variable"):
                # PuLP 4.x API
                var_lookup[safe_name] = prob.add_variable(
                    safe_name, lowBound=lb, upBound=ub, cat=cat
                )
            else:
                # PuLP 2.x / 3.x API
                var_lookup[safe_name] = pulp.LpVariable(
                    safe_name, lowBound=lb, upBound=ub, cat=cat
                )

        # Objective function
        obj_expr = _parse_linear_expression(
            model.objective.expression_plain, symbol_map, var_lookup
        )
        prob += obj_expr, "Objective"

        # Constraints
        for idx, c in enumerate(model.constraints, start=1):
            lhs_str, op, rhs_str = _split_constraint(c.expression_plain)
            lhs_val = _parse_linear_expression(lhs_str, symbol_map, var_lookup)
            rhs_val = _parse_linear_expression(rhs_str, symbol_map, var_lookup)
            cname = f"C_{idx}_{_normalize_symbol(c.id)}"
            if op == "<=":
                prob += (lhs_val <= rhs_val), cname
            elif op == ">=":
                prob += (lhs_val >= rhs_val), cname
            else:
                prob += (lhs_val == rhs_val), cname

        # Select available solver (HiGHS preferred in PuLP 4.x; CBC fallback in PuLP 2/3)
        if hasattr(pulp, "HiGHS"):
            solver = pulp.HiGHS(msg=False, timeLimit=30)
        elif hasattr(pulp, "PULP_CBC_CMD"):
            solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=30)
        else:
            solver = None

        solve_out = prob.solve(solver)

        if hasattr(solve_out, "status_str"):
            # PuLP 4.x LpSolveStats
            status_str = str(solve_out.status_str)
            raw_obj = solve_out.objective if solve_out.has_solution else None
        else:
            # PuLP 2.x / 3.x integer status code
            lp_status_map = getattr(pulp, "LpStatus", {})
            status_str = lp_status_map.get(solve_out, str(solve_out))
            raw_obj = pulp.value(prob.objective) if status_str == "Optimal" else None

        obj_val = None
        var_vals: dict[str, float] = {}
        if status_str.lower() == "optimal":
            status_str = "Optimal"
            obj_val = float(raw_obj) if raw_obj is not None else None
            for safe_name, lp_var in var_lookup.items():
                v = pulp.value(lp_var)
                var_vals[reverse_map[safe_name]] = float(v) if v is not None else 0.0

        return SolveResult(
            status=status_str,
            objective_value=obj_val,
            variable_values=var_vals,
        )
    except Exception as exc:
        return SolveResult(
            status="Error",
            objective_value=None,
            variable_values={},
            error=f"{type(exc).__name__}: {exc}",
        )
