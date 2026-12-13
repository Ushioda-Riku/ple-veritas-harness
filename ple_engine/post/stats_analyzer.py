"""Statistical analysis and competition Pareto pricing engine for PLE benchmarks."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

ArrayLike = Union[Sequence[float], np.ndarray]


@dataclass(frozen=True)
class PairedBootstrapResult:
    n_tasks: int
    k_runs_a: int
    k_runs_b: int
    mean_a: float
    mean_b: float
    mean_diff: float
    clustered_se: float
    ci_low: float
    ci_high: float
    ci_method: str
    p_value_two_sided: float
    within_task_range_a: float
    within_task_range_b: float
    n_resamples: int
    seed: int


@dataclass(frozen=True)
class McNemarResult:
    n_tasks: int
    pass_rate_a: float
    pass_rate_b: float
    n_00: int
    n_01: int
    n_10: int
    n_11: int
    p_value_exact: float
    odds_ratio_ha: float


@dataclass(frozen=True)
class WilcoxonResult:
    n_tasks: int
    n_nonzero: int
    w_plus: float
    w_minus: float
    statistic: float
    p_value: float
    method: str
    rank_biserial_r: float


@dataclass(frozen=True)
class ParetoPoint:
    name: str
    score: float
    cost_usd: float


@dataclass(frozen=True)
class PairwiseParetoComparison:
    baseline: str
    candidate: str
    delta_score: float
    delta_cost_usd: float
    b_dominates_a: bool
    a_dominates_b: bool
    icer_usd_per_point: Optional[float]
    lambda_exchange_rate: Optional[float]
    dominance_interval_note: str


@dataclass(frozen=True)
class ModelPricingTier:
    model_api: str
    display_name: str
    input_per_m: float
    cached_input_per_m: float
    output_per_m: float
    long_context_threshold: Optional[int] = None
    long_input_per_m: Optional[float] = None
    long_cached_input_per_m: Optional[float] = None
    long_output_per_m: Optional[float] = None
    notes: str = ""


@dataclass(frozen=True)
class TokenUsage:
    uncached_input_tokens: int
    cached_input_tokens: int = 0
    output_tokens: int = 0
    prompt_tokens_for_tier: Optional[int] = None


def _collapse_task_runs(scores: ArrayLike) -> Tuple[np.ndarray, int, float]:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 0:
            raise ValueError("scores must be non-empty.")
        return arr, 1, 0.0
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("scores must be non-empty.")
        task_means = np.nanmean(arr, axis=1)
        within_range = float(np.nanmean(np.nanmax(arr, axis=1) - np.nanmin(arr, axis=1)))
        return task_means, int(arr.shape[1]), within_range
    raise ValueError(f"Expected 1D (N,) or 2D (N, K) array, got shape {arr.shape}.")


def _bca_interval(diffs: np.ndarray, boot_means: np.ndarray, alpha: float) -> Tuple[float, float, str]:
    n = diffs.size
    theta_hat = float(np.mean(diffs))
    if np.allclose(diffs, diffs[0]) or np.allclose(boot_means, boot_means[0]):
        return theta_hat, theta_hat, "degenerate_constant"
    eps = 1.0 / (boot_means.size + 1.0)
    prop_less = min(max(float(np.mean(boot_means < theta_hat)), eps), 1.0 - eps)
    z0 = float(stats.norm.ppf(prop_less))
    total = float(np.sum(diffs))
    jack_means = (total - diffs) / (n - 1)
    u = float(np.mean(jack_means)) - jack_means
    denom = float(np.sum(u**2)) ** 1.5
    if denom <= 0.0 or not math.isfinite(denom):
        lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
        return float(lo), float(hi), "percentile_fallback"
    accel = float(np.sum(u**3)) / (6.0 * denom)
    z_lo = float(stats.norm.ppf(alpha / 2.0))
    z_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def _adj(z: float) -> float:
        d = 1.0 - accel * (z0 + z)
        return float(stats.norm.cdf(z)) if abs(d) < 1e-12 else float(stats.norm.cdf(z0 + (z0 + z) / d))

    q_lo = min(max(_adj(z_lo), eps), 1.0 - eps)
    q_hi = min(max(_adj(z_hi), eps), 1.0 - eps)
    if q_lo >= q_hi:
        lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
        return float(lo), float(hi), "percentile_fallback"
    lo, hi = np.quantile(boot_means, [q_lo, q_hi])
    return float(lo), float(hi), "bca"


def task_clustered_paired_bootstrap(
    scores_a: ArrayLike, scores_b: ArrayLike, *,
    n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 42, use_bca: bool = True,
) -> PairedBootstrapResult:
    """Task-clustered paired bootstrap 95% CI (B=10,000, fixed seed) + analytic clustered SE."""
    means_a, k_a, range_a = _collapse_task_runs(scores_a)
    means_b, k_b, range_b = _collapse_task_runs(scores_b)
    if means_a.shape != means_b.shape:
        raise ValueError("Mismatched task counts.")
    n = means_a.size
    if n < 2:
        raise ValueError("At least 2 paired tasks required.")
    diffs = means_b - means_a
    mean_diff = float(np.mean(diffs))
    clustered_se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    if use_bca:
        ci_low, ci_high, ci_method = _bca_interval(diffs, boot_means, alpha)
    else:
        lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
        ci_low, ci_high, ci_method = float(lo), float(hi), "percentile"
    centered = boot_means - mean_diff
    p_two_sided = float((np.sum(np.abs(centered) >= abs(mean_diff)) + 1.0) / (n_resamples + 1.0))
    return PairedBootstrapResult(
        n, k_a, k_b, float(np.mean(means_a)), float(np.mean(means_b)), mean_diff,
        clustered_se, ci_low, ci_high, ci_method, p_two_sided, range_a, range_b, n_resamples, seed,
    )


def exact_mcnemar_test(gate_a: Sequence[Union[bool, int]], gate_b: Sequence[Union[bool, int]]) -> McNemarResult:
    """Exact two-sided binomial McNemar test + Haldane-Anscombe odds ratio."""
    a = np.asarray(gate_a, dtype=bool)
    b = np.asarray(gate_b, dtype=bool)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size == 0:
        raise ValueError("gate_a and gate_b must be non-empty 1D sequences of equal length.")
    n_00 = int(np.sum((~a) & (~b)))
    n_01 = int(np.sum((~a) & b))
    n_10 = int(np.sum(a & (~b)))
    n_11 = int(np.sum(a & b))
    disc = n_01 + n_10
    p_val = 1.0 if disc == 0 else float(stats.binomtest(min(n_01, n_10), n=disc, p=0.5, alternative="two-sided").pvalue)
    return McNemarResult(int(a.size), float(np.mean(a)), float(np.mean(b)), n_00, n_01, n_10, n_11, p_val, float((n_01 + 0.5) / (n_10 + 0.5)))


def exact_wilcoxon_signed_rank(scores_a: ArrayLike, scores_b: ArrayLike, *, zero_tol: float = 1e-12) -> WilcoxonResult:
    """Exact Wilcoxon signed-rank test + matched-pairs rank-biserial r_rb."""
    means_a, _, _ = _collapse_task_runs(scores_a)
    means_b, _, _ = _collapse_task_runs(scores_b)
    diffs = means_b - means_a
    nz_diffs = diffs[np.abs(diffs) > zero_tol]
    n_tasks, n_nonzero = int(diffs.size), int(nz_diffs.size)
    if n_nonzero == 0:
        return WilcoxonResult(n_tasks, 0, 0.0, 0.0, 0.0, 1.0, "all_zero_diffs", 0.0)
    abs_nz = np.abs(nz_diffs)
    ranks = stats.rankdata(abs_nz, method="average")
    w_plus = float(np.sum(ranks[nz_diffs > 0.0]))
    w_minus = float(np.sum(ranks[nz_diffs < 0.0]))
    r_rb = (w_plus - w_minus) / (w_plus + w_minus)
    has_ties = np.unique(abs_nz).size < abs_nz.size
    method = "exact" if (not has_ties and n_nonzero <= 25) else "approx"
    res = stats.wilcoxon(nz_diffs, zero_method="wilcox", alternative="two-sided", method=method)
    return WilcoxonResult(n_tasks, n_nonzero, w_plus, w_minus, float(res.statistic), float(res.pvalue), method, float(r_rb))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        cand = (m - rank_idx) * p_val
        running_max = min(1.0, max(running_max, cand))
        adjusted[orig_idx] = running_max
    return adjusted


def pareto_frontier(points: Sequence[ParetoPoint]) -> List[ParetoPoint]:
    pts = list(points)
    frontier: List[ParetoPoint] = []
    for i, p in enumerate(pts):
        if p.cost_usd <= 0.0:
            raise ValueError(f"Non-positive cost on {p.name}")
        dominated = any(
            i != j and (q.score >= p.score and q.cost_usd <= p.cost_usd) and (q.score > p.score or q.cost_usd < p.cost_usd)
            for j, q in enumerate(pts)
        )
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda pt: (pt.cost_usd, -pt.score))
    return frontier


def compare_pareto_pair(baseline: ParetoPoint, candidate: ParetoPoint) -> PairwiseParetoComparison:
    ds = candidate.score - baseline.score
    dc = candidate.cost_usd - baseline.cost_usd
    b_dom_a = (candidate.score >= baseline.score and candidate.cost_usd <= baseline.cost_usd) and (ds > 0.0 or dc < 0.0)
    a_dom_b = (baseline.score >= candidate.score and baseline.cost_usd <= candidate.cost_usd) and (ds < 0.0 or dc > 0.0)
    icer = None if abs(ds) < 1e-12 else dc / ds
    lam = (math.log(candidate.score / baseline.score) / math.log(candidate.cost_usd / baseline.cost_usd)) if (baseline.score > 0 and candidate.score > 0 and abs(dc) > 1e-12) else None
    note = "Candidate strictly dominates baseline" if b_dom_a else ("Baseline strictly dominates candidate" if a_dom_b else (f"lambda={lam:.4f}" if lam is not None else "Identical"))
    return PairwiseParetoComparison(baseline.name, candidate.name, ds, dc, b_dom_a, a_dom_b, icer, lam, note)


def hypervolume_2d(points: Sequence[ParetoPoint], *, score_scale: float = 100.0, max_cost_usd: float = 100.0, min_cost_usd: float = 0.01) -> float:
    front = pareto_frontier(points)
    if not front:
        return 0.0
    log_span = math.log(max_cost_usd / min_cost_usd)
    coords = sorted(
        [(min(max(1.0 - math.log(max(pt.cost_usd, min_cost_usd) / min_cost_usd) / log_span, 0.0), 1.0), min(max(pt.score / score_scale, 0.0), 1.0)) for pt in front],
        key=lambda xy: (-xy[0], -xy[1]),
    )
    hv, max_y = 0.0, 0.0
    for x, y in coords:
        if y > max_y:
            hv += x * (y - max_y)
            max_y = y
    return float(hv)


DEFAULT_SPONSORED_MODEL_PRICING: Dict[str, ModelPricingTier] = {
    "google-cloud/gemini-4-neon": ModelPricingTier("google-cloud/gemini-4-neon", "Gemini 4 Neon", 3.00, 0.15, 15.00),
    "google-cloud/gemini-4-carbon": ModelPricingTier("google-cloud/gemini-4-carbon", "Gemini 4 Carbon", 4.00, 0.20, 20.00),
    "google-cloud/gemini-4-argon": ModelPricingTier("google-cloud/gemini-4-argon", "Gemini 4 Argon", 4.00, 0.20, 20.00),
    "google-cloud/gemini-4-hydrogen": ModelPricingTier("google-cloud/gemini-4-hydrogen", "Gemini 4 Hydrogen", 1.50, 0.075, 7.50),
    "google-cloud/gemini-3.8-flash": ModelPricingTier("google-cloud/gemini-3.8-flash", "Gemini 3.8 Flash", 1.50, 0.15, 7.50),
    "google-cloud/gemini-3.1-pro-preview": ModelPricingTier("google-cloud/gemini-3.1-pro-preview", "Gemini 3.1 Pro", 2.00, 0.50, 12.00, 200_000, 4.00, 0.40, 18.00),
    "google-cloud/claude-opus-5-5": ModelPricingTier("google-cloud/claude-opus-5-5", "Claude Opus 5.5", 4.00, 0.20, 20.00),
    "google-cloud/glm-5.2": ModelPricingTier("google-cloud/glm-5.2", "GLM 5.2", 1.40, 0.14, 4.40),
    "google-cloud/gemma-4-26b": ModelPricingTier("google-cloud/gemma-4-26b", "Gemma 4 26B A4B", 0.15, 0.015, 0.60),
    "google-cloud/llama-4-maverick": ModelPricingTier("google-cloud/llama-4-maverick", "Llama 4 Maverick", 0.35, 0.35, 1.15),
    "google-cloud/gpt-oss-120b": ModelPricingTier("google-cloud/gpt-oss-120b", "gpt-oss 120B", 0.09, 0.09, 0.36),
}

MODEL_API_ALIASES: Dict[str, str] = {
    "google-cloud/gemini-3.1-pro": "google-cloud/gemini-3.1-pro-preview",
    **{k.removeprefix("google-cloud/"): k for k in DEFAULT_SPONSORED_MODEL_PRICING},
}


class CompetitionPricingCalculator:
    def __init__(self, override_pricing: Optional[Mapping[str, ModelPricingTier]] = None) -> None:
        self._table: Dict[str, ModelPricingTier] = dict(DEFAULT_SPONSORED_MODEL_PRICING)
        if override_pricing:
            for k, t in override_pricing.items():
                self._table[self.resolve_model_id(k, allow_unknown=True)] = t

    def resolve_model_id(self, model_api: str, *, allow_unknown: bool = False) -> str:
        key = model_api.strip().lower()
        canonical = MODEL_API_ALIASES.get(key, key)
        if not allow_unknown and canonical not in self._table:
            raise KeyError(f"Unsupported model_api {model_api!r}")
        return canonical

    def get_tier(self, model_api: str) -> ModelPricingTier:
        return self._table[self.resolve_model_id(model_api)]

    def call_cost_usd(self, model_api: str, usage: TokenUsage) -> float:
        tier = self.get_tier(model_api)
        prompt_size = usage.prompt_tokens_for_tier if usage.prompt_tokens_for_tier is not None else (usage.uncached_input_tokens + usage.cached_input_tokens)
        use_long = bool(tier.long_context_threshold and prompt_size > tier.long_context_threshold and tier.long_input_per_m and tier.long_output_per_m)
        in_r = tier.long_input_per_m if use_long else tier.input_per_m
        ca_r = (tier.long_cached_input_per_m if (use_long and tier.long_cached_input_per_m) else tier.cached_input_per_m)
        out_r = tier.long_output_per_m if use_long else tier.output_per_m
        return float((usage.uncached_input_tokens * in_r + usage.cached_input_tokens * ca_r + usage.output_tokens * out_r) / 1_000_000.0)
