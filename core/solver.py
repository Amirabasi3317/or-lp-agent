"""Numerical LP/MILP solver powered by SciPy's HiGHS backend.

Safely parses `LPModel` plain algebraic expressions using Python's `ast` module
(no `eval`) and solves both continuous LPs (with shadow prices & reduced costs)
and mixed-integer LPs (integer/binary variables).
"""

from __future__ import annotations

import ast
import re
from typing import Optional

from core.schemas import (
    ConstraintSolution,
    LPModel,
    SolutionReport,
    VariableSolution,
)

# Match variable tokens including LaTeX-style braced subscripts, e.g. x_{11}, x_{C1}, x_A, x1
_BRACED_VAR_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\{([^}]+)\}")
_OP_SPLIT_RE = re.compile(r"(<=|>=|==|=)")
_BINDING_TOL = 1e-6


class LinearParseError(ValueError):
    """Raised when an algebraic expression cannot be parsed as a linear form."""


def _normalize_var_symbol(symbol: str) -> str:
    """Convert braced subscripts like `x_{11}` to valid identifier-like `x_11`."""
    return symbol.strip().replace("{", "").replace("}", "").replace(",", "_")


def _prepare_expr_and_varmap(expr: str) -> tuple[str, dict[str, str]]:
    """Replace LaTeX-braced variable names (`x_{11}`) with safe Python identifiers."""
    ident_to_orig: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        orig = match.group(0)
        base = match.group(1)
        sub = match.group(2).strip().replace(",", "_").replace(" ", "")
        ident = re.sub(r"[^A-Za-z0-9_]", "_", f"{base}{sub}" if base.endswith("_") else f"{base}_{sub}")
        ident_to_orig[ident] = orig
        return ident

    prepared = _BRACED_VAR_RE.sub(_repl, expr)
    # Also normalize Unicode operators and implicit multiplication (e.g. `2x_1`, `2(x_1+x_2)`, `)(`)
    prepared = (
        prepared.replace("−", "-")
        .replace("–", "-")
        .replace("×", "*")
        .replace("·", "*")
        .replace("≤", "<=")
        .replace("≥", ">=")
    )
    prepared = re.sub(r"(\d)\s*(?![eE][+-]?\d)([A-Za-z_(])", r"\1*\2", prepared)
    prepared = re.sub(r"(\))\s*(\()", r"\1*\2", prepared)
    return prepared.strip(), ident_to_orig


def _linear_add(
    a: dict[str, float], ca: float, b: dict[str, float], cb: float, sign: float = 1.0
) -> tuple[dict[str, float], float]:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, 0.0) + sign * v
        if abs(nv) > 1e-15:
            out[k] = nv
        else:
            out.pop(k, None)
    return out, ca + sign * cb


def _linear_scale(a: dict[str, float], ca: float, factor: float) -> tuple[dict[str, float], float]:
    if factor == 0.0:
        return {}, 0.0
    return {k: v * factor for k, v in a.items()}, ca * factor


def _eval_linear_ast(node: ast.AST, ident_to_orig: dict[str, str]) -> tuple[dict[str, float], float]:
    """Recursively evaluate an AST node into (coeffs_dict, constant_term)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return {}, float(node.value)
        raise LinearParseError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.Name):
        orig = ident_to_orig.get(node.id, node.id)
        return {orig: 1.0}, 0.0

    if isinstance(node, ast.UnaryOp):
        coeffs, const = _eval_linear_ast(node.operand, ident_to_orig)
        if isinstance(node.op, ast.UAdd):
            return coeffs, const
        if isinstance(node.op, ast.USub):
            return _linear_scale(coeffs, const, -1.0)
        raise LinearParseError(f"Unsupported unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        lc, lconst = _eval_linear_ast(node.left, ident_to_orig)
        rc, rconst = _eval_linear_ast(node.right, ident_to_orig)

        if isinstance(node.op, ast.Add):
            return _linear_add(lc, lconst, rc, rconst, sign=1.0)
        if isinstance(node.op, ast.Sub):
            return _linear_add(lc, lconst, rc, rconst, sign=-1.0)
        if isinstance(node.op, ast.Mult):
            if not lc:
                return _linear_scale(rc, rconst, lconst)
            if not rc:
                return _linear_scale(lc, lconst, rconst)
            raise LinearParseError("Nonlinear multiplication of decision variables detected.")
        if isinstance(node.op, ast.Div):
            if rc:
                raise LinearParseError("Nonlinear division by a decision variable detected.")
            if rconst == 0.0:
                raise LinearParseError("Division by zero in linear expression.")
            return _linear_scale(lc, lconst, 1.0 / rconst)
        raise LinearParseError(f"Unsupported binary operator: {type(node.op).__name__}")

    raise LinearParseError(f"Unsupported syntax element: {type(node).__name__}")


def parse_linear_expression(expr: str) -> tuple[dict[str, float], float]:
    """Parse an algebraic string like `3*x_1 + 2*(x_2 - x_3) + 5` into (coeffs, const)."""
    prepared, ident_to_orig = _prepare_expr_and_varmap(expr)
    if not prepared:
        raise LinearParseError("Expression is empty.")
    try:
        tree = ast.parse(prepared, mode="eval")
    except SyntaxError as exc:
        raise LinearParseError(f"Syntax error in expression `{expr}`: {exc.msg}") from exc
    return _eval_linear_ast(tree.body, ident_to_orig)


def parse_linear_constraint(expr: str) -> tuple[dict[str, float], str, float]:
    """Parse a constraint like `2*x_1 + x_2 <= 100` into (coeffs, op, rhs)."""
    if ";" in expr:
        raise LinearParseError(f"Multiple constraints packed with `;`: `{expr}`")
    parts = _OP_SPLIT_RE.split(expr.strip())
    if len(parts) != 3:
        raise LinearParseError(
            f"Constraint must contain exactly one comparison operator (`<=`, `>=`, `=`): `{expr}`"
        )
    lhs_str, op, rhs_str = parts[0].strip(), parts[1], parts[2].strip()
    if op == "==":
        op = "="
    lc, lconst = parse_linear_expression(lhs_str)
    rc, rconst = parse_linear_expression(rhs_str)
    # Move all variable terms to LHS and constants to RHS
    coeffs, _ = _linear_add(lc, 0.0, rc, 0.0, sign=-1.0)
    rhs = rconst - lconst
    return coeffs, op, rhs


def _match_declared_var(name: str, declared: dict[str, object]) -> Optional[str]:
    """Resolve a parsed variable token against declared `LPModel.decision_variables`."""
    if name in declared:
        return name
    norm = _normalize_var_symbol(name)
    for sym in declared:
        if _normalize_var_symbol(sym) == norm:
            return sym
    return None


def solve_lp_model(model: LPModel) -> SolutionReport:
    """Solve an `LPModel` numerically using SciPy's HiGHS LP/MILP solver."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    except ImportError as exc:
        return SolutionReport(
            status="error",
            message=f"SciPy is required for numerical solving (`pip install scipy`): {exc}",
        )

    try:
        # 1. Parse objective
        obj_coeffs, obj_const = parse_linear_expression(model.objective.expression_plain)

        # 2. Parse constraints
        parsed_constraints: list[tuple[str, str, dict[str, float], str, float]] = []
        for c in model.constraints:
            coeffs, op, rhs = parse_linear_constraint(c.expression_plain)
            parsed_constraints.append((c.id, c.name, coeffs, op, rhs))

        # 3. Build variable index map (supports indexed placeholders expanded in expressions)
        declared_map = {v.symbol: v for v in model.decision_variables}
        all_used: list[str] = []
        for name in obj_coeffs:
            if name not in all_used:
                all_used.append(name)
        for _, _, coeffs, _, _ in parsed_constraints:
            for name in coeffs:
                if name not in all_used:
                    all_used.append(name)

        # Decide variable list:
        # Use declared variables directly when all referenced tokens match them;
        # otherwise handle common indexed families (e.g. declared `x_i` vs used `x_1, x_2` or `x_{11}`).
        var_symbols: list[str] = []
        var_bounds_list: list[tuple[Optional[float], Optional[float]]] = []
        var_types_list: list[str] = []

        unmatched = [n for n in all_used if _match_declared_var(n, declared_map) is None]
        if not unmatched:
            for v in model.decision_variables:
                lb = 0.0 if v.var_type == "binary" and v.lower_bound is None else v.lower_bound
                ub = 1.0 if v.var_type == "binary" and v.upper_bound is None else v.upper_bound
                var_symbols.append(v.symbol)
                var_bounds_list.append((lb, ub))
                var_types_list.append(v.var_type)
            remap = {
                n: _match_declared_var(n, declared_map) or n
                for n in all_used
            }
        else:
            # Map unmatched concrete variables by matching single declared prefix if unambiguous
            # (e.g., `x_C1` matches declared `x_i`, `s_1` matches declared `s_j`)
            def _infer_template(tok: str):
                prefix = tok.split("_")[0] + "_"
                candidates = [
                    v for sym, v in declared_map.items()
                    if sym.startswith(prefix) and len(sym.split("_")) == 2 and len(sym.split("_")[1]) <= 2
                ]
                return candidates[0] if len(candidates) == 1 else None

            resolved_templates: dict[str, object] = {}
            for tok in all_used:
                matched = _match_declared_var(tok, declared_map)
                if matched is not None:
                    resolved_templates[tok] = declared_map[matched]
                else:
                    tmpl = _infer_template(tok)
                    if tmpl is None:
                        raise LinearParseError(
                            f"Variable `{tok}` is used in expressions but does not match any declared decision variable "
                            f"({list(declared_map.keys())})."
                        )
                    resolved_templates[tok] = tmpl

            remap = {}
            for tok in all_used:
                v = resolved_templates[tok]
                lb = 0.0 if v.var_type == "binary" and v.lower_bound is None else v.lower_bound
                ub = 1.0 if v.var_type == "binary" and v.upper_bound is None else v.upper_bound
                var_symbols.append(tok)
                var_bounds_list.append((lb, ub))
                var_types_list.append(v.var_type)
                remap[tok] = tok

        n_vars = len(var_symbols)
        if n_vars == 0:
            raise LinearParseError("Model contains no solvable decision variables.")
        var_idx = {sym: i for i, sym in enumerate(var_symbols)}

        # 4. Objective vector (HiGHS minimizes; negate for maximize)
        is_max = model.objective.sense == "maximize"
        c_vec = np.zeros(n_vars, dtype=float)
        for name, coef in obj_coeffs.items():
            sym = remap[name]
            c_vec[var_idx[sym]] += -coef if is_max else coef

        # 5. Constraint matrices
        A_ub, b_ub, ub_meta = [], [], []
        A_eq, b_eq, eq_meta = [], [], []
        for cid, cname, coeffs, op, rhs in parsed_constraints:
            row = np.zeros(n_vars, dtype=float)
            for name, coef in coeffs.items():
                row[var_idx[remap[name]]] += coef
            if op == "<=":
                A_ub.append(row)
                b_ub.append(rhs)
                ub_meta.append((cid, cname, op, rhs, row))
            elif op == ">=":
                A_ub.append(-row)
                b_ub.append(-rhs)
                ub_meta.append((cid, cname, op, rhs, row))
            else:
                A_eq.append(row)
                b_eq.append(rhs)
                eq_meta.append((cid, cname, op, rhs, row))

        has_int = any(t in ("integer", "binary") for t in var_types_list)

        # 6. Solve
        if has_int:
            integrality = np.array(
                [1 if t in ("integer", "binary") else 0 for t in var_types_list],
                dtype=int,
            )
            lb_arr = np.array([-np.inf if lb is None else float(lb) for lb, _ in var_bounds_list])
            ub_arr = np.array([np.inf if ub is None else float(ub) for _, ub in var_bounds_list])
            milp_constraints = []
            if A_ub:
                milp_constraints.append(
                    LinearConstraint(np.vstack(A_ub), -np.inf, np.array(b_ub, dtype=float))
                )
            if A_eq:
                eq_arr = np.array(b_eq, dtype=float)
                milp_constraints.append(LinearConstraint(np.vstack(A_eq), eq_arr, eq_arr))

            res = milp(
                c=c_vec,
                integrality=integrality,
                bounds=Bounds(lb_arr, ub_arr),
                constraints=milp_constraints or None,
            )
            if not res.success:
                st = "infeasible" if res.status == 2 else ("unbounded" if res.status == 3 else "error")
                return SolutionReport(
                    solver="scipy-highs-milp",
                    status=st,
                    is_milp=True,
                    message=str(res.message),
                )
            x_opt = res.x
            obj_val = float(-res.fun + obj_const if is_max else res.fun + obj_const)
            var_sols = [
                VariableSolution(symbol=var_symbols[i], value=round(float(x_opt[i]), 6))
                for i in range(n_vars)
            ]
            con_sols: list[ConstraintSolution] = []
            for cid, cname, op, rhs, row in ub_meta + eq_meta:
                lhs_val = float(row @ x_opt)
                slack = rhs - lhs_val if op == "<=" else (lhs_val - rhs if op == ">=" else rhs - lhs_val)
                con_sols.append(
                    ConstraintSolution(
                        id=cid,
                        name=cname,
                        lhs_value=round(lhs_val, 6),
                        operator=op,
                        rhs_value=round(rhs, 6),
                        slack=round(slack, 6),
                        is_binding=abs(slack) <= _BINDING_TOL,
                        shadow_price=None,
                    )
                )
            # Also compute continuous LP relaxation for MILPs to report integrality gap
            lp_relax_obj: Optional[float] = None
            int_gap: Optional[float] = None
            try:
                rel_res = linprog(
                    c=c_vec,
                    A_ub=np.vstack(A_ub) if A_ub else None,
                    b_ub=np.array(b_ub, dtype=float) if A_ub else None,
                    A_eq=np.vstack(A_eq) if A_eq else None,
                    b_eq=np.array(b_eq, dtype=float) if A_eq else None,
                    bounds=var_bounds_list,
                    method="highs",
                )
                if rel_res.success:
                    lp_relax_obj = round(
                        float(-rel_res.fun + obj_const if is_max else rel_res.fun + obj_const),
                        6,
                    )
                    int_gap = round(abs(lp_relax_obj - obj_val), 6)
            except Exception:
                pass

            return SolutionReport(
                solver="scipy-highs-milp",
                status="optimal",
                is_milp=True,
                objective_value=round(obj_val, 6),
                lp_relaxation_objective=lp_relax_obj,
                integrality_gap=int_gap,
                variables=var_sols,
                constraints=con_sols,
                message="Optimal MILP solution found (HiGHS).",
            )

        # Continuous LP -> get primal values, shadow prices (marginals), and reduced costs
        res = linprog(
            c=c_vec,
            A_ub=np.vstack(A_ub) if A_ub else None,
            b_ub=np.array(b_ub, dtype=float) if A_ub else None,
            A_eq=np.vstack(A_eq) if A_eq else None,
            b_eq=np.array(b_eq, dtype=float) if A_eq else None,
            bounds=var_bounds_list,
            method="highs",
        )
        if not res.success:
            st = "infeasible" if res.status == 2 else ("unbounded" if res.status == 3 else "error")
            return SolutionReport(
                solver="scipy-highs",
                status=st,
                is_milp=False,
                message=str(res.message),
            )

        x_opt = res.x
        obj_val = float(-res.fun + obj_const if is_max else res.fun + obj_const)
        rc_arr = getattr(res.lower, "marginals", None)
        var_sols = []
        for i in range(n_vars):
            rc_val = None
            if rc_arr is not None and i < len(rc_arr):
                raw_rc = float(rc_arr[i])
                rc_val = round(-raw_rc if is_max else raw_rc, 6)
            var_sols.append(
                VariableSolution(
                    symbol=var_symbols[i],
                    value=round(float(x_opt[i]), 6),
                    reduced_cost=rc_val,
                )
            )

        con_sols = []
        ineq_marginals = getattr(res.ineqlin, "marginals", None) if A_ub else None
        for idx, (cid, cname, op, rhs, row) in enumerate(ub_meta):
            lhs_val = float(row @ x_opt)
            slack = rhs - lhs_val if op == "<=" else lhs_val - rhs
            sp = None
            if ineq_marginals is not None and idx < len(ineq_marginals):
                raw_m = float(ineq_marginals[idx])
                # Adjust sign for max vs min and >= negation so shadow price = dZ*/d(RHS)
                signed = raw_m if op == "<=" else -raw_m
                sp = round(-signed if is_max else signed, 6)
            con_sols.append(
                ConstraintSolution(
                    id=cid,
                    name=cname,
                    lhs_value=round(lhs_val, 6),
                    operator=op,
                    rhs_value=round(rhs, 6),
                    slack=round(slack, 6),
                    is_binding=abs(slack) <= _BINDING_TOL,
                    shadow_price=sp,
                )
            )

        eq_marginals = getattr(res.eqlin, "marginals", None) if A_eq else None
        for idx, (cid, cname, op, rhs, row) in enumerate(eq_meta):
            lhs_val = float(row @ x_opt)
            slack = rhs - lhs_val
            sp = None
            if eq_marginals is not None and idx < len(eq_marginals):
                raw_m = float(eq_marginals[idx])
                sp = round(-raw_m if is_max else raw_m, 6)
            con_sols.append(
                ConstraintSolution(
                    id=cid,
                    name=cname,
                    lhs_value=round(lhs_val, 6),
                    operator=op,
                    rhs_value=round(rhs, 6),
                    slack=round(slack, 6),
                    is_binding=abs(slack) <= _BINDING_TOL,
                    shadow_price=sp,
                )
            )

        return SolutionReport(
            solver="scipy-highs",
            status="optimal",
            is_milp=False,
            objective_value=round(obj_val, 6),
            variables=var_sols,
            constraints=con_sols,
            message="Optimal LP solution found (HiGHS).",
        )

    except Exception as exc:
        return SolutionReport(
            solver="scipy-highs",
            status="error",
            message=f"{type(exc).__name__}: {exc}",
        )
