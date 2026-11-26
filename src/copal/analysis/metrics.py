"""Declarative per-model metric expressions and COPAL ranking configuration.

Supports safe, AST-validated expressions over collected prediction tables, e.g.:

    AF3.iptm[A,B] + AF3.iptm[C,D]
    max(Boltz2.iptm[A,B], Boltz2.iptm[B,A])
    Boltz2.binding_affinity_probability[A,B]
    -RF3.pae_interface[A,B]
    mean(iptm[A,C], iptm[B,D])

No Python ``eval`` is used; only numeric literals, arithmetic operators
(``+``, ``-``, ``*``, ``/``, unary ``+``/``-``), whitelisted reductions
(``max``, ``min``, ``mean``, ``sum``, ``abs``), and metric references
(optionally model-qualified and/or chain-pair indexed) are accepted.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

PoolMethod = Literal["max", "mean", "median", "min"]
VALID_POOLS: tuple[PoolMethod, ...] = ("max", "mean", "median", "min")

AGGREGATIONS: tuple[str, ...] = (
    "rrf",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "weighted_sum",
    "weighted_rrf",
)
DEFAULT_AGGREGATION = "sum"
DEFAULT_RRF_K = 60

METRIC_ALIASES: dict[str, str] = {
    "binding_affinity_probability": "affinity_probability_binary",
    "binding_affinity_value": "affinity_pred_value",
    "mean_pae_interface": "pae_interface",
}

_ALLOWED_PREFIXES_BY_SOURCE: dict[str, frozenset[str]] = {
    "af3": frozenset({"af3"}),
    "boltz2": frozenset({"boltz2"}),
    "boltz2affinity": frozenset({"boltz2", "boltz2affinity"}),
    "rf3": frozenset({"rf3"}),
}

_ALLOWED_FUNCS = frozenset({"max", "min", "mean", "sum", "abs"})


@dataclass(frozen=True)
class ModelMetricSpec:
    """Configuration for ranking a single model track."""

    name: str
    source: str
    metric: str
    pool: PoolMethod = "max"
    higher_is_better: bool = True

    def __post_init__(self) -> None:
        if self.pool not in VALID_POOLS:
            raise ValueError(
                f"Invalid pool {self.pool!r} for model {self.name!r}; expected one of {VALID_POOLS}"
            )
        # Validate expression syntax up front so config errors fail fast.
        _parse_expr(self.metric)


@dataclass(frozen=True)
class EnsembleSpec:
    """Configuration for aggregating per-model ranks into the COPAL ensemble."""

    include: tuple[str, ...] = ("af3", "boltz2", "boltz2affinity", "rf3")
    aggregation: str = DEFAULT_AGGREGATION
    rrf_k: int = DEFAULT_RRF_K
    weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(
                f"Unknown aggregation {self.aggregation!r}; expected one of {AGGREGATIONS}"
            )
        if self.rrf_k < 0:
            raise ValueError(f"rrf_k must be >= 0, got {self.rrf_k}")
        for model, weight in self.weights.items():
            if float(weight) < 0:
                raise ValueError(f"Ensemble weight for {model!r} must be >= 0, got {weight}")


@dataclass(frozen=True)
class RankingConfig:
    """Complete ranking specification: per-model metric specs + ensemble aggregation."""

    models: dict[str, ModelMetricSpec]
    ensemble: EnsembleSpec

    def with_overrides(
        self,
        *,
        metric_overrides: Mapping[str, str] | None = None,
        pool_overrides: Mapping[str, str] | None = None,
        aggregation: str | None = None,
        rrf_k: int | None = None,
        include: list[str] | tuple[str, ...] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> RankingConfig:
        """Return a new RankingConfig with selective CLI or Hydra overrides applied."""
        models = dict(self.models)
        if metric_overrides:
            for raw_key, expr in metric_overrides.items():
                key = raw_key.strip().lower()
                if key in models:
                    existing = models[key]
                    models[key] = ModelMetricSpec(
                        name=existing.name,
                        source=existing.source,
                        metric=expr,
                        pool=existing.pool,
                        higher_is_better=existing.higher_is_better,
                    )
                else:
                    models[key] = ModelMetricSpec(name=key, source=key, metric=expr)
        if pool_overrides:
            for raw_key, pool in pool_overrides.items():
                key = raw_key.strip().lower()
                if key not in models:
                    raise KeyError(f"Cannot override pool for unknown model track {key!r}")
                existing = models[key]
                models[key] = ModelMetricSpec(
                    name=existing.name,
                    source=existing.source,
                    metric=existing.metric,
                    pool=pool,  # type: ignore[arg-type]
                    higher_is_better=existing.higher_is_better,
                )

        merged_weights = dict(self.ensemble.weights)
        if weights:
            merged_weights.update({k.strip().lower(): float(v) for k, v in weights.items()})

        ens = EnsembleSpec(
            include=tuple(m.strip().lower() for m in include) if include is not None else self.ensemble.include,
            aggregation=aggregation if aggregation is not None else self.ensemble.aggregation,
            rrf_k=rrf_k if rrf_k is not None else self.ensemble.rrf_k,
            weights=merged_weights,
        )
        return RankingConfig(models=models, ensemble=ens)


def default_ranking_config(
    *,
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
) -> RankingConfig:
    """Canonical COPAL paper ranking configuration."""
    return RankingConfig(
        models={
            "af3": ModelMetricSpec(
                name="af3", source="af3", metric="iptm", pool="max", higher_is_better=True
            ),
            "boltz2": ModelMetricSpec(
                name="boltz2", source="boltz2", metric="iptm", pool="max", higher_is_better=True
            ),
            "boltz2affinity": ModelMetricSpec(
                name="boltz2affinity",
                source="boltz2affinity",
                metric="affinity_probability_binary",
                pool="max",
                higher_is_better=True,
            ),
            "rf3": ModelMetricSpec(
                name="rf3", source="rf3", metric="iptm", pool="max", higher_is_better=True
            ),
        },
        ensemble=EnsembleSpec(
            include=("af3", "boltz2", "boltz2affinity", "rf3"),
            aggregation=aggregation,
            rrf_k=rrf_k,
            weights={},
        ),
    )


def ranking_config_from_dict(
    raw: Mapping[str, Any] | None,
    *,
    default_aggregation: str = DEFAULT_AGGREGATION,
    default_rrf_k: int = DEFAULT_RRF_K,
) -> RankingConfig:
    """Parse a Hydra/YAML `ranking` dict into a validated `RankingConfig`."""
    base = default_ranking_config(aggregation=default_aggregation, rrf_k=default_rrf_k)
    if not raw:
        return base

    raw_models = raw.get("models")
    models: dict[str, ModelMetricSpec] = {}
    if raw_models:
        for track_name, entry in raw_models.items():
            key = str(track_name).strip().lower()
            if isinstance(entry, str):
                default_spec = base.models.get(key)
                source = default_spec.source if default_spec else key
                models[key] = ModelMetricSpec(name=key, source=source, metric=entry)
            elif isinstance(entry, Mapping):
                default_spec = base.models.get(key)
                source = str(entry.get("source", default_spec.source if default_spec else key)).strip().lower()
                metric = str(entry.get("metric", default_spec.metric if default_spec else "iptm"))
                pool = str(entry.get("pool", default_spec.pool if default_spec else "max")).strip().lower()
                higher = bool(
                    entry.get(
                        "higher_is_better",
                        default_spec.higher_is_better if default_spec else True,
                    )
                )
                models[key] = ModelMetricSpec(
                    name=key,
                    source=source,
                    metric=metric,
                    pool=pool,  # type: ignore[arg-type]
                    higher_is_better=higher,
                )
            else:
                raise ValueError(f"Invalid ranking model spec for {track_name!r}: {entry!r}")
    else:
        models = dict(base.models)

    raw_ens = raw.get("ensemble") or {}
    include_raw = raw_ens.get("include")
    include = (
        tuple(str(m).strip().lower() for m in include_raw)
        if include_raw is not None
        else tuple(models.keys())
    )
    aggregation = str(raw_ens.get("aggregation", default_aggregation))
    rrf_k = int(raw_ens.get("rrf_k", default_rrf_k))
    weights_raw = raw_ens.get("weights") or {}
    weights = {str(k).strip().lower(): float(v) for k, v in weights_raw.items()}

    return RankingConfig(
        models=models,
        ensemble=EnsembleSpec(
            include=include,
            aggregation=aggregation,
            rrf_k=rrf_k,
            weights=weights,
        ),
    )


def load_ranking_config(path: Path) -> RankingConfig:
    """Load a `RankingConfig` from a standalone YAML file (with or without a top-level `ranking:` key)."""
    with Path(path).open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(data).__name__}")
    section = data.get("ranking", data)
    return ranking_config_from_dict(section)


def _parse_expr(expr: str) -> ast.Expression:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid metric expression {expr!r}: {exc.msg}") from exc
    return tree


def _extract_chain_token(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id.strip().upper()
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip().upper()
    raise ValueError(f"Chain identifier must be a chain letter like A or 'A', got {ast.dump(node)}")


def _extract_metric_ref(node: ast.AST) -> tuple[str | None, str, tuple[str, str] | None]:
    """Parse `[Model.]metric[[ChainI, ChainJ]]` AST into `(model_prefix, metric_name, pair)`."""
    pair: tuple[str, str] | None = None
    target = node
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if not isinstance(sl, ast.Tuple) or len(sl.elts) != 2:
            raise ValueError(
                "Chain-pair indexing requires exactly two chains, e.g. iptm[A,B]"
            )
        pair = (_extract_chain_token(sl.elts[0]), _extract_chain_token(sl.elts[1]))
        target = node.value

    if isinstance(target, ast.Name):
        return None, target.id, pair
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return target.value.id, target.attr, pair
    raise ValueError(f"Unsupported metric reference: {ast.dump(node)}")


def _resolve_metric_series(
    df: pd.DataFrame,
    model_prefix: str | None,
    raw_metric: str,
    pair: tuple[str, str] | None,
    *,
    source_model: str | None = None,
) -> pd.Series:
    if model_prefix is not None and source_model is not None:
        allowed = _ALLOWED_PREFIXES_BY_SOURCE.get(source_model.lower(), frozenset({source_model.lower()}))
        if model_prefix.lower() not in allowed:
            raise ValueError(
                f"Metric prefix {model_prefix!r} does not match model source {source_model!r}. "
                "Per-model expressions operate on one model's samples; combine models in ensemble."
            )

    canonical = METRIC_ALIASES.get(raw_metric, raw_metric)
    candidates: list[str] = []
    if pair is not None:
        ci, cj = pair
        candidates.extend([f"{canonical}__{ci}_{cj}", f"{raw_metric}__{ci}_{cj}"])
        if "affinity" in canonical:
            candidates.extend([canonical, raw_metric])
        elif {ci, cj} == {"A", "B"}:
            # Backward-compatible 1:1 fallback for pre-collected tables without __A_B columns.
            candidates.extend([canonical, raw_metric])
    else:
        candidates.extend([raw_metric, canonical])

    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").astype(float)

    available = sorted(
        c
        for c in df.columns
        if c not in {"batch_idx", "structure_path", "luxr", "ahl", "luxr_ahl", "seed", "model"}
    )
    pair_str = f"[{pair[0]},{pair[1]}]" if pair else ""
    raise KeyError(
        f"Metric {raw_metric}{pair_str} not found in DataFrame columns. "
        f"Tried {candidates}; available metric columns: {available}"
    )


def _as_series(value: pd.Series | float, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.astype(float)
    return pd.Series(float(value), index=index, dtype=float)


def evaluate_metric_expression(
    df: pd.DataFrame,
    expr: str,
    *,
    source_model: str | None = None,
) -> pd.Series:
    """Safely evaluate a metric expression against per-sample rows in `df`."""
    tree = _parse_expr(expr)

    def _eval(node: ast.AST) -> pd.Series | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)

        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            prefix, metric_name, pair = _extract_metric_ref(node)
            return _resolve_metric_series(
                df, prefix, metric_name, pair, source_model=source_model
            )

        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise ValueError(
                    f"Unsupported function call in metric expression {expr!r}; "
                    f"allowed functions: {sorted(_ALLOWED_FUNCS)}"
                )
            if node.keywords:
                raise ValueError(f"Keyword arguments are not supported in {expr!r}")
            if not node.args:
                raise ValueError(f"Function {node.func.id}() requires at least one argument")
            args = [_as_series(_eval(arg), df.index) for arg in node.args]
            fn = node.func.id
            if fn == "abs":
                if len(args) != 1:
                    raise ValueError("abs() takes exactly one argument")
                return args[0].abs()
            stacked = pd.concat(args, axis=1)
            if fn == "max":
                return stacked.max(axis=1, skipna=False)
            if fn == "min":
                return stacked.min(axis=1, skipna=False)
            if fn == "mean":
                return stacked.mean(axis=1, skipna=False)
            if fn == "sum":
                return stacked.sum(axis=1, skipna=False)

        raise ValueError(
            f"Unsupported syntax {type(node).__name__} in metric expression {expr!r}"
        )

    result = _eval(tree.body)
    return _as_series(result, df.index)
