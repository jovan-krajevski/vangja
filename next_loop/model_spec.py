"""Parse Vangja models from the working dataset design Markdown files.

The design files remain living Python-in-Markdown documents: the first model
code block is the proposed long-context model and the second is the proposed
short-target model.  This module extracts those expressions with a strict,
no-builtins AST evaluator so changing a design file changes what
``/train_eval`` and the downstream commands fit — without ever running a fit
during design editing/explanation.
"""

from __future__ import annotations

import ast
import copy
import re
from pathlib import Path
from typing import Any, Iterable

from vangja import (
    FlatTrend,
    FourierSeasonality,
    LinearTrend,
    UniformConstant,
)
from vangja.components import BetaConstant, NormalConstant
from vangja.time_series import TimeSeriesModel

ALLOWED_MODEL_NAMES: dict[str, Any] = {
    "FlatTrend": FlatTrend,
    "LinearTrend": LinearTrend,
    "FourierSeasonality": FourierSeasonality,
    "UniformConstant": UniformConstant,
    "NormalConstant": NormalConstant,
    "BetaConstant": BetaConstant,
}

ALLOWED_AST_NODES = (
    ast.Expression,
    ast.Expr,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.Add,
    ast.Mult,
    ast.Pow,
    ast.UnaryOp,
    ast.USub,
    ast.UAdd,
    ast.List,
    ast.Tuple,
)


class DesignModelError(RuntimeError):
    """Raised when a design file's model code block cannot be parsed safely."""


def extract_fenced_code_blocks(text: str, language: str = "python") -> list[str]:
    """Return fenced code blocks, preserving order.

    Matches ```python ... ``` and bare ``` blocks (the design files use
    ``python``).  Non-python fenced blocks are ignored when a language is
    requested.
    """
    pattern = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
    blocks: list[str] = []
    for match in pattern.finditer(text):
        info = (match.group(1) or "").strip().split()[0].lower() if match.group(1).strip() else ""
        if language and info and info != language.lower():
            continue
        blocks.append(match.group(2))
    return blocks


def _validate_ast(node: ast.AST, allowed_names: Iterable[str]) -> None:
    """Reject anything outside simple component-expression arithmetic."""
    names = set(allowed_names)
    for child in ast.walk(node):
        if not isinstance(child, ALLOWED_AST_NODES):
            raise DesignModelError(
                f"unsupported syntax in design model block: {type(child).__name__}"
            )
        if isinstance(child, ast.Name) and child.id not in names:
            raise DesignModelError(
                f"unknown name {child.id!r} in design model block; only Vangja "
                "component constructors are allowed"
            )
        if isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in names:
                raise DesignModelError(
                    "only direct Vangja component constructors may be called in "
                    "design model blocks"
                )


def _eval_expression(node: ast.AST) -> Any:
    expr = ast.Expression(body=node)  # type: ignore[arg-type]
    ast.fix_missing_locations(expr)
    namespace: dict[str, Any] = {"__builtins__": {}}
    namespace.update(ALLOWED_MODEL_NAMES)
    return eval(compile(expr, "<design-model>", "eval"), namespace, {})


def models_from_code_block(block: str) -> list[TimeSeriesModel]:
    """Evaluate a fenced block and return Vangja model expressions it defines.

    The design Markdown writes component additions as a line-leading ``+``
    continuation (e.g. ``LinearTrend(...)\n+ UniformConstant(...)``).  Wrap
    the block in parentheses first so Python treats the whole model as one
    expression; fall back to the unwrapped form for blocks that are ordinary
    statement sequences/assignments.
    """
    tree = None
    for candidate in (f"(\n{block}\n)", block):
        try:
            tree = ast.parse(candidate)
            break
        except SyntaxError:
            continue
    if tree is None:
        try:
            ast.parse(block)
        except SyntaxError as exc:
            raise DesignModelError(f"could not parse design model block: {exc}") from exc
        raise DesignModelError("could not parse design model block")
    found: list[TimeSeriesModel] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # docstring-like comment expression
            _validate_ast(stmt.value, ALLOWED_MODEL_NAMES)
            value = _eval_expression(stmt.value)
            if isinstance(value, TimeSeriesModel):
                found.append(value)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            value_node = stmt.value
            if value_node is None:
                continue
            _validate_ast(value_node, ALLOWED_MODEL_NAMES)
            value = _eval_expression(value_node)
            if isinstance(value, TimeSeriesModel):
                found.append(value)
    return found


def _leaf_components(model: TimeSeriesModel) -> list[TimeSeriesModel]:
    leaves = getattr(model, "_get_leaf_components", None)
    if callable(leaves):
        return list(leaves())
    if hasattr(model, "left") and hasattr(model, "right"):
        out: list[TimeSeriesModel] = []
        for side in (model.left, model.right):
            if isinstance(side, TimeSeriesModel):
                out.extend(_leaf_components(side))
        return out
    return [model]


def model_uses_transfer(model: TimeSeriesModel) -> bool:
    for leaf in _leaf_components(model):
        if getattr(leaf, "tune_method", None) in {"prior_from_idata", "parametric"}:
            return True
        if getattr(leaf, "delta_tune_method", None) in {"prior_from_idata", "parametric"}:
            return True
    return False


def model_has_transfer_prior(model: TimeSeriesModel) -> bool:
    return any(
        getattr(leaf, "tune_method", None) == "prior_from_idata"
        or getattr(leaf, "delta_tune_method", None) == "prior_from_idata"
        for leaf in _leaf_components(model)
    )


def parse_design_models(path: Path) -> tuple[TimeSeriesModel, TimeSeriesModel]:
    """Return ``(context_model, target_model)`` from the design Markdown file.

    The proposed long-context expression is the first model expression in the
    document; the short-target expression is the first expression that uses
    transfer (``prior_from_idata``/``parametric``), falling back to the second
    model expression if no transfer is present.  Callers receive fresh Vangja
    component instances (copy.deepcopy) so fitting cannot mutate the parsed
    template used elsewhere.
    """
    text = Path(path).read_text(encoding="utf-8")
    models: list[TimeSeriesModel] = []
    for block in extract_fenced_code_blocks(text):
        try:
            models.extend(models_from_code_block(block))
        except DesignModelError:
            # Non-model snippets (e.g. illustrative code if a user adds one)
            # are skipped only if they fail to yield a model; if a block looks
            # like a model expression but is malformed, report at the end when
            # no pair can be found.  Current design files have exactly two
            # valid model blocks.
            continue
    if len(models) < 2:
        raise DesignModelError(
            f"expected two model expressions (context then target) in {path}, "
            f"found {len(models)}"
        )
    context = copy.deepcopy(models[0])
    target_candidates = [m for m in models[1:] if model_has_transfer_prior(m)]
    target = copy.deepcopy(target_candidates[0] if target_candidates else models[1])
    return context, target


def parse_design_models_with_source(
    path: Path,
) -> tuple[TimeSeriesModel, TimeSeriesModel, list[str]]:
    """Like :func:`parse_design_models` but also returns the fenced blocks."""
    models = parse_design_models(path)
    return models[0], models[1], extract_fenced_code_blocks(
        Path(path).read_text(encoding="utf-8")
    )


def clone_model(model: TimeSeriesModel) -> TimeSeriesModel:
    return copy.deepcopy(model)


def strip_transfer(model: TimeSeriesModel) -> TimeSeriesModel:
    """Return a copy with all transfer/regularisation settings disabled."""
    out = copy.deepcopy(model)
    for leaf in _leaf_components(out):
        if hasattr(leaf, "tune_method"):
            leaf.tune_method = None
        if hasattr(leaf, "delta_tune_method"):
            leaf.delta_tune_method = None
        if hasattr(leaf, "loss_factor_for_tune"):
            leaf.loss_factor_for_tune = 0.0
    return out


def force_individual_pooling(model: TimeSeriesModel) -> TimeSeriesModel:
    """Return a copy with all leaf components set to individual pooling."""
    out = copy.deepcopy(model)
    for leaf in _leaf_components(out):
        if hasattr(leaf, "pool_type"):
            leaf.pool_type = "individual"
        if hasattr(leaf, "delta_pool_type"):
            leaf.delta_pool_type = "individual"
    return out


def scale_component_priors(model: TimeSeriesModel, factor: float) -> dict[str, float]:
    """Scale context prior widths for prior-sensitivity diagnostics.

    Scales ``intercept_sd`` and ``beta_sd`` on every leaf that exposes them
    (and ``slope_sd``/``delta_sd`` if a design later adds a trend context).
    Returns the fields changed and their new values for the manifest.
    """
    if factor <= 0:
        raise ValueError("prior scale factor must be positive")
    changed: dict[str, float] = {}
    for leaf in _leaf_components(model):
        for field in ("intercept_sd", "beta_sd", "slope_sd", "delta_sd"):
            if hasattr(leaf, field):
                value = getattr(leaf, field)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    new_value = float(value) * float(factor)
                    setattr(leaf, field, new_value)
                    changed[f"{type(leaf).__name__}.{field}"] = new_value
    return changed


def model_component_summary(model: TimeSeriesModel) -> list[dict[str, Any]]:
    """Structured summary of every leaf component for /explain and manifests."""
    rows: list[dict[str, Any]] = []
    for idx, leaf in enumerate(_leaf_components(model)):
        row: dict[str, Any] = {
            "index": idx,
            "class": type(leaf).__name__,
            "pool_type": getattr(leaf, "pool_type", None),
            "tune_method": getattr(leaf, "tune_method", None),
            "loss_factor_for_tune": getattr(leaf, "loss_factor_for_tune", None),
        }
        for field in (
            "period",
            "series_order",
            "n_changepoints",
            "delta_side",
            "delta_pool_type",
            "delta_tune_method",
            "shrinkage_strength",
            "lower",
            "upper",
            "shared_anchor",
            "initial_value",
            "intercept_mean",
            "intercept_sd",
            "slope_mean",
            "slope_sd",
            "delta_mean",
            "delta_sd",
            "beta_mean",
            "beta_sd",
            "shift_for_tune",
            "override_beta_mean_for_tune",
            "override_beta_sd_for_tune",
        ):
            if hasattr(leaf, field):
                value = getattr(leaf, field)
                if isinstance(value, (str, int, float, bool)) or value is None:
                    row[field] = value
                else:
                    row[field] = repr(value)
        rows.append(row)
    return rows


def describe_model_components(model: TimeSeriesModel) -> str:
    """Human-readable component summary in plain bullet lines."""
    lines: list[str] = []
    for row in model_component_summary(model):
        cls = row["class"]
        if cls == "FourierSeasonality":
            lines.append(
                f"- {cls}: period={row.get('period')}, order={row.get('series_order')}, "
                f"pool={row.get('pool_type')}, tune={row.get('tune_method')}, "
                f"loss_factor_for_tune={row.get('loss_factor_for_tune')}, "
                f"beta_sd={row.get('beta_sd')}, shrinkage={row.get('shrinkage_strength')}"
            )
        elif cls in {"LinearTrend", "FlatTrend"}:
            bits = [
                f"{cls}",
                f"pool={row.get('pool_type')}",
                f"tune={row.get('tune_method')}",
                f"loss_factor_for_tune={row.get('loss_factor_for_tune')}",
            ]
            if cls == "LinearTrend":
                bits.extend(
                    [
                        f"n_changepoints={row.get('n_changepoints')}",
                        f"delta_side={row.get('delta_side')}",
                        f"delta_pool_type={row.get('delta_pool_type')}",
                        f"slope_sd={row.get('slope_sd')}",
                        f"intercept_sd={row.get('intercept_sd')}",
                    ]
                )
            else:
                bits.extend(
                    [
                        f"intercept_mean={row.get('intercept_mean')}",
                        f"intercept_sd={row.get('intercept_sd')}",
                    ]
                )
            lines.append("- " + ", ".join(bits))
        elif cls in {"UniformConstant", "NormalConstant", "BetaConstant"}:
            bits = [
                f"{cls}",
                f"lower={row.get('lower')}",
                f"upper={row.get('upper')}",
                f"pool={row.get('pool_type')}",
                f"tune={row.get('tune_method')}",
                f"shrinkage={row.get('shrinkage_strength')}",
            ]
            if cls == "UniformConstant" and row.get("shared_anchor") is not None:
                bits.append(f"shared_anchor={row.get('shared_anchor')}")
            lines.append("- " + ", ".join(bits))
        else:
            lines.append(f"- {cls}: {row}")
    return "\n".join(lines)
