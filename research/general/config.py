"""Versioned configuration for the current engine."""
from dataclasses import dataclass, field
import math
import pandas as pd

@dataclass(frozen=True)
class ResearchClock:
    # None: UTC elapsed-time research. Otherwise exact native row sequence.
    observations_per_day: int | None = None
    observations_per_bar: dict[str, int] = field(default_factory=dict)
    days_per_year: float = 365.
    week_days: int = 5
    month_days: int = 21

    def __post_init__(self):
        if not math.isfinite(self.days_per_year) or self.days_per_year <= 0:
            raise ValueError("Declare the annualization basis.")
        if self.observations_per_day is not None:
            if type(self.observations_per_day) is not int or self.observations_per_day < 1:
                raise ValueError("Positive integer native observations/day required.")
            if not self.observations_per_bar or any(type(v) is not int or v<1 for v in self.observations_per_bar.values()):
                raise ValueError("Declare every native candle size.")
        elif self.observations_per_bar:
            raise ValueError("Native candle sizes require an observation clock.")
        if min(self.week_days,self.month_days)<1:
            raise ValueError("Invalid diagnostic period.")

    @property
    def market(self): return self.observations_per_day is not None

@dataclass(frozen=True)
class ResearchProtocol:
    horizons: tuple[str, ...]
    clock: ResearchClock = field(default_factory=ResearchClock)
    block_days: int | None = None
    # Default calendar scheduling is historical four years / six months.
    # Sequence scheduling MUST be explicit in market-day equivalents.
    initial_days: int | None = None
    evaluation_days: int | None = None
    calibration_fraction: float = .20
    adaptive_days: int = 30
    cusum_span: int = 100
    cusum_threshold: float = 1.
    n_boot: int = 4999
    seed: int = 42
    alpha: float = .05
    min_plateau: int = 3
    correlation_threshold: float = .8
    alternative: str = "greater"
    contrasts: tuple[str, ...] = ("directional",)
    required_contrasts: tuple[str, ...] = ("directional",)
    # Separate directional tracks can share the union of their discovery neighborhoods.
    joint_refinement_contrasts: tuple[str, ...] = ()
    discovery_fraction: float = 2/3
    batch_size: int = 128
    holding_time_horizons: bool = False

    def __post_init__(self):
        h=tuple(pd.Timedelta(x) for x in self.horizons)
        if (not h and not self.holding_time_horizons) or len(set(h))!=len(h) or any(pd.isna(v) or v<=pd.Timedelta(0) for v in h):
            raise ValueError("Declare unique positive target durations.")
        if self.holding_time_horizons:
            if h or self.block_days is None or self.clock.market:
                raise ValueError("Adaptive horizons require an empty fixed-horizon list, explicit minimum block days, and UTC panel clock.")
            if not self.joint_refinement_contrasts or len(self.required_contrasts)!=1:
                raise ValueError("Adaptive horizons require the shared directional tracks.")
        if self.block_days is None:
            object.__setattr__(self,"block_days",max(1,math.ceil(2*max(h)/pd.Timedelta("1d"))))
        if type(self.block_days) is not int or self.block_days<1:
            raise ValueError("Bootstrap block length must be a positive integer.")
        if (self.initial_days is None)!=(self.evaluation_days is None):
            raise ValueError("Supply both initial and evaluation durations, or neither.")
        if self.clock.market and self.initial_days is None:
            raise ValueError("Specify initial_days and evaluation_days on the native-row clock.")
        if self.initial_days is not None and (type(self.initial_days) is not int or type(self.evaluation_days) is not int or min(self.initial_days,self.evaluation_days)<1):
            raise ValueError("Fold durations must be positive integer clock-days.")
        if self.alternative not in ("greater","two-sided"):
            raise ValueError("Specify a valid directional alternative.")
        allowed={"directional","bullish_vs_zero","bearish_vs_zero"}
        if not self.contrasts or len(set(self.contrasts))!=len(self.contrasts) or not set(self.contrasts)<=allowed or not self.required_contrasts or not set(self.required_contrasts)<=set(self.contrasts):
            raise ValueError("Declare the tested and required contrasts.")
        if self.joint_refinement_contrasts and (
            len(set(self.joint_refinement_contrasts))!=len(self.joint_refinement_contrasts)
            or not set(self.joint_refinement_contrasts)<={"bullish_vs_zero","bearish_vs_zero"}
            or not set(self.joint_refinement_contrasts)<=set(self.contrasts)
            or len(self.required_contrasts)!=1
            or self.required_contrasts[0] not in self.joint_refinement_contrasts):
            raise ValueError("Joint refinement requires a declared one-sided track in the shared family.")
        if not (0<self.calibration_fraction<1 and self.adaptive_days>=1 and self.cusum_span>=2 and self.cusum_threshold>0 and self.n_boot>=99 and 0<self.alpha<1 and self.min_plateau>=3 and 0<=self.correlation_threshold<=1 and 0<self.discovery_fraction<1 and self.batch_size>=1):
            raise ValueError("Invalid protocol settings.")
