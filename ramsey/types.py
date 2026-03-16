from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Sequence, Tuple


Color = int  # 0..colors-1


class FitModel(str, enum.Enum):
    LOGISTIC = "logistic"
    GOMPERTZ = "gompertz"
    BOTH = "both"


@dataclass(frozen=True)
class RunConfig:
    k_values: Sequence[int]
    n_min: int
    n_max: int
    trials: int
    seed: int
    colors: int = 2
    workers: int = 0  # 0 => cpu_count-1 in implementation
    exhaustive_max_n: int = 6
    extend_trials: bool = False
    cache_db_path: str = "ramsey_cache.sqlite3"
    derivative_analysis: bool = True
    first_hit_cdf: bool = False
    near_miss: bool = False
    fit_model: FitModel = FitModel.BOTH
    export_report: bool = False
    output_prefix: str = "ramsey"


@dataclass
class NStats:
    n: int
    k: int
    trials_requested: int
    trials_used: int
    successes: int  # no monochromatic K_k in any color (or in 2-color mode: neither red nor blue)

    # Monochromatic clique counts per coloring (total across colors)
    mono_count_mean: float
    mono_count_var: float
    mono_count_hist: Dict[int, int]  # count -> frequency

    # Per-color failure attribution (2-color or multi-color)
    failures_by_color: Dict[Color, int]  # number of colorings where that color produced >=1 K_k
    failures_both_colors: int  # number of colorings where >=2 colors produced a K_k (for 2 colors: both red and blue)

    # Proportions derived
    p_success: float
    wilson_ci_95: Tuple[float, float]
    p_failure_by_color: Dict[Color, float]
    p_failure_both: float

    # RNG balance checks
    rng_balance_failures: int = 0


@dataclass
class RunResult:
    config: RunConfig
    stats_by_k: Dict[int, Sequence[NStats]]
    warnings: Sequence[str] = field(default_factory=list)


@dataclass
class TransitionStats:
    k: int
    model_selected: Literal["logistic", "gompertz"]
    aic_logistic: float
    aic_gompertz: float

    n0: float
    delta_n: float
    n_lo_75: float
    n_hi_25: float
    n_peak: float
    a: float
    area_under_curve: float
    n_zero: float
    n_zero_ci95: Tuple[float, float]

