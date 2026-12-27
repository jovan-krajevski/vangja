"""Dataset registry and metadata for the human-driven next_loop.

The loop processes datasets one explicit command at a time.  This module is
the single place that maps the stable command IDs (``A2_opsd`` ...) to their
slugs, proposal documents, protocol metadata and implementation status.
Nothing here runs a fit, fetch or forecast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DESIGN_DIR = Path("next_loop") / "design"

DATASET_ORDER: tuple[str, ...] = (
    "A2_opsd",
    "A7_pedestrian",
    "A5_ozone",
    "A4_mortality",
    "A3_solar",
    "A1_buildingsbench",
    "A8_bikeshare",
    "A6_camels",
    "dev/smart_home",
    "stocks",
)


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    slug: str
    title: str
    frequency: str
    freq_alias: str
    short_length: str
    horizons: dict[str, str]
    units: str
    origins: str
    context: str
    target: str
    pooling_regime: str  # "local", "shared" or "conditional"
    scaling: str
    transform: str
    description: str
    adapter: str | None = None
    default_t1_origins: tuple[str, ...] = ()
    default_t2_origins: tuple[str, ...] = ()
    default_representative_units: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def design_relpath(self) -> str:
        return (DESIGN_DIR / f"{self.slug}_DESIGN.md").as_posix()

    def design_path(self, root: Path) -> Path:
        return root / self.design_relpath


_DATASETS: dict[str, DatasetSpec] = {
    "A2_opsd": DatasetSpec(
        dataset_id="A2_opsd",
        slug="opsd_load",
        title="OPSD country electricity load",
        frequency="daily",
        freq_alias="D",
        short_length="91 days (local calendar days, >=18 valid hours/day)",
        horizons={"T1": "91 days", "T2": "365 days"},
        units="38 country codes with OPSD actual-load columns before eligibility screening; earlier training-only diagnostics had 36 countries with >=73 valid days at origin 2018-01-01 (CS n=0 and MK n=71 excluded), pending the formal fit-free screening",
        origins="Confirmation split on untouched pre-2018 origins: four 13-week-spaced T1 origins (2016-01-01, 2016-04-01, 2016-07-01, 2016-10-01) and two T2 origins (2016-01-01, 2016-04-01); earlier 2018 origins are archived exploratory only", 
        context="NASA POWER daily T2M at each country capital over a trailing 5-year window ending at origin-1 (e.g. 2013-01-01..2017-12-31, n=1,826, for origin 2018-01-01); each country has its own local context",
        target="OPSD country daily mean electricity load (MW), aggregated from hourly cet_cest_timestamp local calendar days (>=18 valid hours/day); transparency actual-load column with frozen power_statistics fallback",
        pooling_regime="local",
        scaling="Target maxabs/individual on each training window only (MW preserved with zero fixed); context signed T2M maxabs/individual over the 5-year context only; shared t_scale_params normalized to the context window; forecasts inverse-scaled to MW",
        transform="none (additive load in MW)",
        description=(
            "Country-level electricity demand from the Open Power System Data "
            "(OPSD) 60-minute single-index time series (2019-06-05 snapshot, "
            "CC BY 4). Raw hourly load is aggregated to local calendar days; "
            "thousands of megawatts per country. The long context is local "
            "capital temperature, which peaks in summer while heating-dominated "
            "load often peaks in winter (anti-phase), so the proposed target "
            "model uses a sign/scale UniformConstant on the annual Fourier term."
        ),
        adapter="opsd",
        default_t1_origins=("2016-01-01", "2016-04-01", "2016-07-01", "2016-10-01"),
        default_t2_origins=("2016-01-01", "2016-04-01"),
        default_representative_units=("DE", "FR"),
        notes=(
            "Context amendment adopted from human review: trailing 5-year window ending at origin-1, not full 1981 history.",
            "The human explicitly accepted local temperature -> local load transfer; partial pooling is only between the local long and local short series (no cross-country pooling).",
        ),
        extra={"min_context_obs": 1500, "context_years": 5},
    ),
    "A7_pedestrian": DatasetSpec(
        dataset_id="A7_pedestrian",
        slug="melbourne_pedestrian",
        title="Melbourne pedestrian counts",
        frequency="daily",
        freq_alias="D",
        short_length="91 days",
        horizons={"T1": "91 days", "T2": "365 days"},
        units="66 sensors before eligibility (sensors with shorter records are eligible only through the same coverage/origin gate)",
        origins="Confirmation split on untouched pre-2018 origins: four 13-week-spaced T1 origins (2016-01-01, 2016-04-01, 2016-07-01, 2016-10-01) and two T2 origins (2016-01-01, 2016-04-01); earlier 2018 origins are archived exploratory only", 
        context="NASA POWER daily mean T2M at Melbourne from 1981-01-01 onward, truncated at origin-1; ONE shared long context for all sensors in the proposed design (raw temperature context, no comfort-index transform)",
        target="City of Melbourne pedestrian counts per sensor, hourly aggregated to local calendar-day totals (>=18 valid hours/day), primary analysis truncated at 2019-12-31 to avoid the 2020 COVID collapse; raw target counts with no log transform (additive model on maxabs-scaled counts)",
        pooling_regime="shared",
        scaling="Sensor daily-count target maxabs/individual on each training window only (raw counts, no transform); shared Melbourne daily T2M context maxabs/individual over the historical context window only; shared t_scale_params; forecasts inverse-scaled back to raw counts",
        transform="none (additive raw counts on maxabs-scaled target; raw-count reporting)",
        description=(
            "City of Melbourne pedestrian-counting sensor panel distributed "
            "through the Monash Time Series Forecasting Archive (CC BY 4). "
            "The panel includes sensors with natural long and short histories. "
            "The canonical proposal uses one shared raw daily mean temperature (T2M) "
            "context from 1981 onward truncated at origin minus one day, additive "
            "maxabs-scaled counts with no log transform, annual Fourier order 3 "
            "transferred from the temperature posterior multiplied by an "
            "identity-centered positive UniformConstant, and a target-only weekly "
            "Fourier order 2; partial pooling across sensors uses shrinkage_strength=100. "
            "No target-horizon outcomes were used."
        ),
        adapter="melbourne_pedestrian",
        default_t1_origins=("2016-01-01", "2016-04-01", "2016-07-01", "2016-10-01"),
        default_t2_origins=("2016-01-01", "2016-04-01"),
        default_representative_units=(),
        notes=(
            "Shared long context: per human clarification partial pooling must be used across all short series (sensors) in addition to transfer from the shared temperature posterior.",
            "Context uses the full NASA POWER daily T2M history from 1981 onward truncated at origin-1; target/context transforms are none (raw-T2M/maxabs design kept per human decision).",
        ),
        extra={},
    ),
    "A5_ozone": DatasetSpec(
        dataset_id="A5_ozone",
        slug="epa_ozone",
        title="EPA AQS daily ozone (MDA8)",
        frequency="daily",
        freq_alias="D",
        short_length="91 days",
        horizons={"T1": "91 days", "T2": "365 days"},
        units="~1,228 monitoring sites in 2023; 300-800 expected after >=10-year history and coverage screening",
        origins="Confirmation split on untouched pre-2018 origins: four 13-week-spaced T1 origins (2016-01-01, 2016-04-01, 2016-07-01, 2016-10-01) and two T2 origins (2016-01-01, 2016-04-01); earlier 2018 origins are archived exploratory only", 
        context="NASA POWER daily T2M at each monitoring site's coordinates over a trailing 10-year window ending at origin-1 (e.g. 2008-01-01..2017-12-31, n=3,653 at origin 2018-01-01); local context per site",
        target="Daily maximum 8-hour ozone (MDA8, ppm) per monitoring site from public annual ZIP files, aggregated to site-day daily max",
        pooling_regime="local",
        scaling="Site ozone target maxabs/individual on each training window only; local site T2M maxabs context; shared t_scale_params; forecasts inverse-scaled to ppm",
        transform="none (additive concentration in ppm; fit-free zero/skew screening)",
        description=(
            "Daily maximum 8-hour ozone measurements from the US EPA Air "
            "Quality System (AQS) public annual ZIP files (US public domain). "
            "Higher temperature/sunlight generally increases photochemical "
            "ozone production (expected positive in-phase annual relationship), "
            "with site-specific NOx/weather heterogeneity and a possible "
            "weekday/weekend cycle."
        ),
        adapter="epa_ozone",
        default_t1_origins=("2016-01-01", "2016-04-01", "2016-07-01", "2016-10-01"),
        default_t2_origins=("2016-01-01", "2016-04-01"),
        default_representative_units=(),
        extra={"context_years": 10},
        notes=(
            "Local site-coordinate temperature context over a trailing 10-year window ending at origin-1: partial pooling only between the local long and local short series, no cross-site pooling.",
        ),
    ),
    "A4_mortality": DatasetSpec(
        dataset_id="A4_mortality",
        slug="eurostat_mortality",
        title="Eurostat NUTS3 weekly mortality",
        frequency="weekly",
        freq_alias="W",
        short_length="13 weeks",
        horizons={"T1": "13 weeks", "T2": "52 weeks"},
        units="~1,506 geo codes raw including aggregates; ~500-1,000 usable NUTS3 regions after completeness/minimum-deaths screening",
        origins="4 quarterly-type 13-week origins spaced 13 weeks apart; 52-week horizons where supported; COVID years 2020-2022 excluded from primary origins",
        context="Peer NUTS3 region in the same country chosen by a deterministic pre-registered pairing rule (never the target itself); national aggregate only as a labelled mechanical control; each pair has its own local peer context",
        target="Weekly all-cause deaths per NUTS3 region from Eurostat demo_r_mwk3_t (2000-W01 onward; ISO weeks including week 53 handling)",
        pooling_regime="local",
        scaling="Region weekly-death target maxabs/individual on each 13-week training window only; paired peer-region context maxabs on the long context only; shared t_scale_params on weekly grid; forecasts inverse-scaled to weekly deaths",
        transform="none (additive weekly deaths)",
        description=(
            "Weekly all-cause mortality counts for European NUTS3 regions from "
            "Eurostat's public API (CC BY 4). Mortality has a winter peak and "
            "an ageing/local trend; the paired peer region in the same country "
            "shares the winter-peak annual phase. The weekly period-in-days "
            "seasonal-cap gate caveat is documented in the proposal."
        ),
        adapter="eurostat_mortality",
        default_t1_origins=("2018-01-01", "2018-04-01", "2018-07-01", "2018-10-01"),
        default_t2_origins=("2018-01-01", "2018-04-01"),
        default_representative_units=(),
        notes=(
            "Paired peer-region context: partial pooling only between the local long and local short series; no cross-region pooling.",
            "Weekly data: seasonal-cap gate compares period in days to twice the observation count; report the unit caveat and do not compare cap effects across frequencies.",
        ),
    ),
    "A3_solar": DatasetSpec(
        dataset_id="A3_solar",
        slug="monash_solar",
        title="Monash solar PV stations",
        frequency="daily",
        freq_alias="D",
        short_length="91 days",
        horizons={"T1": "91 days", "T2": "365 days (1-origin sensitivity where supported by the one-year record)"},
        units="137 PV stations before eligibility",
        origins="2 non-overlapping T1 origins per station (the one-year 2006 record supports two 91-day targets); 365-day horizon only as a 1-origin sensitivity where possible",
        context="NASA POWER daily ALLSKY_SFC_SW_DWN irradiance at the Alabama site, 1981 onward cut at origin-1; ONE shared long context for all stations",
        target="Daily energy per PV station aggregated within local calendar days from 10-minute output",
        pooling_regime="shared",
        scaling="Station daily-energy target maxabs/individual on each training window only; shared irradiance context maxabs; shared t_scale_params; forecasts inverse-scaled to energy",
        transform="none (additive normalized daily energy)",
        description=(
            "Monash solar PV 10-minute generation dataset (137 stations, "
            "Alabama, one year 2006; CC BY 4). Solar geometry gives a very "
            "strong annual cycle with a known positive, in-phase irradiance to "
            "PV relationship; this is the benchmark's positive control. Fixed "
            "capacity implies no expected trend and no weekly behavioral cycle."
        ),
        adapter="monash_solar",
        default_t1_origins=("2006-04-01", "2006-07-01"),
        default_t2_origins=(),
        default_representative_units=(),
        notes=(
            "Shared long context: per human clarification partial pooling must be used across all stations/short series in addition to transfer from the shared irradiance posterior.",
        ),
    ),
    "A1_buildingsbench": DatasetSpec(
        dataset_id="A1_buildingsbench",
        slug="buildingsbench",
        title="BuildingsBench 200-building transfer subset",
        frequency="daily",
        freq_alias="D",
        short_length="91 days",
        horizons={"T1": "91 days", "T2": "365 days where building-year span supports it"},
        units="200 externally frozen transfer buildings (100 commercial + 100 residential) before eligibility",
        origins="T1 ~4 origins where the building panel supports them; T2 where >=2 years support; pre-register min(3, available) and report actual counts",
        context="NASA POWER daily T2M at each building's true/actual location (44 years); local context per building. Never use the dummy CONUS latlon for non-CONUS datasets",
        target="Daily mean electricity load (kWh) per building from the BuildingsBench frozen transfer list, hourly meters aggregated to local calendar days",
        pooling_regime="local",
        scaling="Building daily-load target maxabs/individual on each training window only; true-location T2M maxabs on context only; shared t_scale_params; forecasts inverse-scaled to kWh",
        transform="none (additive load in kWh)",
        description=(
            "BuildingsBench transfer subset (100 commercial + 100 residential "
            "buildings; code BSD-3 and data licences per source dataset to "
            "verify at fetch) paired with NASA POWER temperature at each "
            "building's actual location. Load combines baseload, weather-driven "
            "heating/cooling and occupancy schedules; the heating/cooling sign "
            "varies by building and climate, so the proposal permits sign flip "
            "and amplitude scale via a bounded uniform constant."
        ),
        adapter="buildingsbench",
        default_t1_origins=("2018-01-01", "2018-04-01", "2018-07-01", "2018-10-01"),
        default_t2_origins=("2018-01-01", "2018-04-01"),
        default_representative_units=(),
        notes=(
            "Local true-location building context: partial pooling only between the local long and local short series; no cross-building pooling.",
            "Check true actual_location vs dummy CONUS latlon during data fetch/screening.",
        ),
    ),
    "A8_bikeshare": DatasetSpec(
        dataset_id="A8_bikeshare",
        slug="bike_share",
        title="Bike-share daily rides",
        frequency="daily",
        freq_alias="D",
        short_length="91 days",
        horizons={"T1": "91 days", "T2": "365 days"},
        units="System-level 6-10 cities or station-level ~200-2,000 stations per city before deterministic pre-registered sampling; exact scope to confirm at explain/approval",
        origins="4 quarterly T1 origins; T2 where supported; exclude 2020 ridership collapse/COVID from primary origins",
        context="NASA POWER daily T2M at city coordinates, 1981 onward cut at origin-1. Pooling regime depends on confirmed scope: single shared city context -> shared-context pooling; multi-city city-specific local T2M -> local long-short pairs with no cross-city pooling",
        target="Daily rides per station (preferred) or system from public Citi Bike/Divvy trip files; deterministic pre-registered sample if station-level is too large/churny; 2020 collapse excluded",
        pooling_regime="conditional",
        scaling="Station/system daily-rides target maxabs/individual on each training window only; city T2M maxabs on context only; shared t_scale_params; forecasts inverse-scaled to rides; log/multiplicative alternative flagged",
        transform="none primary (additive maxabs daily rides); multiplicative/log alternative requires approval",
        description=(
            "Bike-share daily rides from public Citi Bike and Chicago Divvy "
            "monthly trip files (licence/terms to verify at fetch, trip files "
            "aggregated to daily counts; 2020 collapse excluded). Warmer/drier "
            "weather is expected to increase cycling (positive in-phase annual "
            "relationship), with strong weekly commuter/weekend cycles and "
            "system/station growth trends."
        ),
        adapter="bike_share",
        default_t1_origins=("2018-01-01", "2018-04-01", "2018-07-01", "2018-10-01"),
        default_t2_origins=("2018-01-01", "2018-04-01"),
        default_representative_units=(),
        notes=(
            "Conditional pooling scope: if one city context is shared by all short series, apply shared-context partial pooling across short series; if multi-city city-specific contexts, apply local long-short pair pooling only (no cross-city pooling). Confirm after explain.",
        ),
    ),
    "A6_camels": DatasetSpec(
        dataset_id="A6_camels",
        slug="camels_streamflow",
        title="CAMELS daily streamflow",
        frequency="daily",
        freq_alias="D",
        short_length="91 days",
        horizons={"T1": "91 days", "T2": "365 days"},
        units="671 CAMELS basins raw; 150-300 expected after completeness/pairing rules",
        origins="4 quarterly T1 origins; T2 where supported",
        context="Peer CAMELS basin in the same hydro-climatic region chosen by a deterministic pre-registered pairing rule (never target itself); local peer context per basin",
        target="Daily discharge (mm/day) per CAMELS basin, derived from the frozen Zenodo record; proposed log1p transform before maxabs (requires approval)",
        pooling_regime="local",
        scaling="Basin daily discharge log1p then maxabs/individual on each training window only (proposed); paired peer basin same transform/maxabs on context only; shared t_scale_params; forecasts back-transformed/inverse-scaled to raw mm/day for metrics",
        transform="proposed log1p before maxabs for context, target and all baselines, with back-transform to raw mm/day for scoring; requires approval",
        description=(
            "Daily streamflow for CAMELS basins (671 basins, 1980-2014; Zenodo "
            "record 15529996, ~15 GB archive to derive a compact streamflow "
            "CSV; CC BY 4). Snow/rain hydrological annual cycles are shared by "
            "neighbouring basins in the same region; streamflow is strongly "
            "right-skewed, motivating the proposed log1p transform."
        ),
        adapter="camels_streamflow",
        default_t1_origins=("2010-01-01", "2010-04-01", "2010-07-01", "2010-10-01"),
        default_t2_origins=("2010-01-01", "2010-04-01"),
        default_representative_units=(),
        notes=(
            "Local paired peer-basin context: partial pooling only between the local long and local short series; no cross-basin pooling.",
            "Heavy fetch and proposed log1p transform are flagged for approval; reject/defer with exact reason if practical budget exceeded.",
        ),
    ),
    "dev/smart_home": DatasetSpec(
        dataset_id="dev/smart_home",
        slug="smart_home",
        title="Smart-home development showcase",
        frequency="daily",
        freq_alias="D",
        short_length="91 days",
        horizons={"T1": "260 days", "T2": "169 days"},
        units="4 appliance-level daily-average series (Fridge, Furnace 1, Furnace 2, Wine cellar)",
        origins="Development showcase: primary origin 2016-04-01 (260-day primary horizon) and rolling origin 2016-07-01 (169-day horizon); development-only, never confirmation evidence",
        context="Boston daily mean temperature from the frozen smart-home legacy data, shared across all four appliance series and truncated at origin-1",
        target="Daily-average appliance energy (kW) per appliance from fixed_case_studies/smart_home/data/smart_home_daily.csv",
        pooling_regime="shared",
        scaling="Appliance target maxabs/individual on each 91-day training window only; shared Boston temperature context maxabs/individual; shared t_scale_params; forecasts inverse-scaled to kW",
        transform="none (additive kW)",
        description=(
            "The smart-home dataset is retained strictly as a development showcase. "
            "Vangja was developed and tested on these appliance series, so any result is "
            "retrospective and illustrative, never confirmatory evidence. The four short "
            "appliance series share one long Boston daily temperature context."
        ),
        adapter="smart_home",
        default_t1_origins=("2016-04-01",),
        default_t2_origins=("2016-07-01",),
        default_representative_units=("Fridge [kW]", "Furnace 1 [kW]"),
        notes=(
            "Development-only showcase; report as such in the paper and never count as confirmation evidence.",
            "Corrected two-stage model: Stage-1 temperature posterior transferred to a Stage-2 joint hierarchical model containing the context group and all four appliance groups with partial pooling.",
        ),
        extra={"paper_role": "development_showcase", "extra_study": True, "development_only": True, "min_train_obs": 73},
    ),
    "stocks": DatasetSpec(
        dataset_id="stocks",
        slug="stocks",
        title="Stocks intentional negative result",
        frequency="daily trading days",
        freq_alias="D",
        short_length="91 calendar days (~63 trading days; minimum 50 observations)",
        horizons={"T1": "365 days"},
        units="S&P 500 constituents at each origin reconstructed from the frozen Wikipedia membership snapshot",
        origins="New confirmation origins: 24 monthly origins from 2015-01-01 through 2016-12-01; earlier 2013-01..2014-12 development and 2023-01..2024-12 confirmation origins are archived exploratory only because those evaluations were already inspected",
        context="S&P 500 index (^GSPC) daily typical price over the trailing 1460 calendar days ending origin-1; one shared context per origin",
        target="Daily typical price of S&P 500 constituents at the origin date, trading days only, from the frozen stock cache",
        pooling_regime="shared",
        scaling="Stock target maxabs/individual on each 91-calendar-day training window only; ^GSPC context maxabs/individual; shared t_scale_params; forecasts inverse-scaled to typical price",
        transform="none",
        description=(
            "The stocks study is retained as an intentional negative result showing where "
            "Vangja can fail. The long context is the S&P 500 index and the short target "
            "series are the index constituents at each origin. The corrected evaluation uses "
            "new untouched 2015-2016 origins; the earlier 2013-2014 and 2023-2024 origins "
            "are archived exploratory only."
        ),
        adapter="stocks",
        default_t1_origins=('2015-01-01', '2015-02-01', '2015-03-01', '2015-04-01', '2015-05-01', '2015-06-01', '2015-07-01', '2015-08-01', '2015-09-01', '2015-10-01', '2015-11-01', '2015-12-01', '2016-01-01', '2016-02-01', '2016-03-01', '2016-04-01', '2016-05-01', '2016-06-01', '2016-07-01', '2016-08-01', '2016-09-01', '2016-10-01', '2016-11-01', '2016-12-01'),
        default_t2_origins=(),
        default_representative_units=("AAPL", "MSFT"),
        notes=(
            "Intentional negative result; report honestly and never count as positive confirmation evidence.",
            "Trading-day observations: 365-calendar-day horizon has ~252 trading observations; eligibility minimum coverage is 55% of the 365-day span.",
            "Corrected two-stage model: Stage-1 ^GSPC posterior transferred to a Stage-2 joint hierarchical model containing the ^GSPC context group and stock groups with partial pooling.",
        ),
        extra={
            "paper_role": "negative_result",
            "extra_study": True,
            "min_train_obs": 50,
            "min_horizon_coverage_fraction": 0.55,
            "context_window_days": 1460,
            "seasonal_period": 5,
        },
    ),
}


def get_dataset(dataset_or_slug: str) -> DatasetSpec:
    """Look up a dataset by command ID or slug (case-insensitive)."""
    key = str(dataset_or_slug).strip()
    if key in _DATASETS:
        return _DATASETS[key]
    lowered = key.lower()
    for spec in _DATASETS.values():
        if spec.slug.lower() == lowered:
            return spec
    raise KeyError(
        f"unknown dataset {dataset_or_slug!r}; valid IDs: {', '.join(DATASET_ORDER)}"
    )


def all_datasets() -> list[DatasetSpec]:
    return [_DATASETS[dataset_id] for dataset_id in DATASET_ORDER]


def benchmark_datasets() -> list[DatasetSpec]:
    return [spec for spec in all_datasets() if not spec.extra.get("extra_study")]


def is_development_only(spec: DatasetSpec) -> bool:
    """True when human design approval is explicitly waived for development use."""
    return bool(spec.extra.get("development_only") or spec.extra.get("paper_role") == "development_showcase")


def min_horizon_obs(spec: DatasetSpec | None, steps: int) -> int:
    fraction = 0.8
    if spec is not None:
        fraction = float(spec.extra.get("min_horizon_coverage_fraction", 0.8))
    return int(math.ceil(fraction * int(steps)))


def dataset_ids() -> list[str]:
    return list(DATASET_ORDER)


def min_train_obs(spec: DatasetSpec) -> int:
    """Minimum training observations for eligibility (91-day window)."""
    if spec.extra.get("min_train_obs") is not None:
        return int(spec.extra["min_train_obs"])
    return 73 if spec.freq_alias == "D" else 10


def min_context_obs(spec: DatasetSpec) -> int:
    """Minimum context observations required before fitting."""
    if spec.extra.get("min_context_obs") is not None:
        return int(spec.extra["min_context_obs"])
    return 365 if spec.freq_alias == "D" else 104


def context_years(spec: DatasetSpec) -> int | None:
    value = spec.extra.get("context_years")
    return int(value) if value is not None else None


def train_days(spec: DatasetSpec) -> int:
    return int(spec.extra.get("train_days", 91))


def horizon_steps(label: str) -> int:
    """Parse the first integer from a horizon label (days or weeks/steps)."""
    import re
    match = re.search(r"(\d+)", str(label))
    if not match:
        raise ValueError(f"cannot parse horizon length from {label!r}")
    return int(match.group(1))


def horizon_end(origin, steps: int, freq_alias: str):
    import pandas as pd
    dates = pd.date_range(pd.Timestamp(origin), periods=int(steps), freq=freq_alias)
    return dates[-1] if len(dates) else pd.Timestamp(origin)


def format_pooling_statement(spec: DatasetSpec) -> str:
    """Return the explicit partial-pooling explanation for /explain and docs."""
    if spec.pooling_regime == "shared":
        return (
            "Partial pooling across all short series: **YES**. The long time "
            "series is the same for all short series, so per the human "
            "clarification the target panel must be fitted jointly with "
            "partial pooling across all short series as well as receiving the "
            "transfer prior from the shared context posterior. The "
            "TimeSeers-like comparator is the same joint panel with partial "
            "pooling across short series and no transfer; Vangja + partial "
            "pooling + transfer is the same panel plus transfer. Confirm exact "
            "scope after /explain."
        )
    if spec.pooling_regime == "local":
        return (
            "Partial pooling across all short series: **NOT APPLICABLE**. Each "
            "short series has its own local long context, so no cross-country/"
            "cross-site/cross-building/cross-region/cross-basin partial pooling "
            "across short series will be performed. Per the human "
            "clarification, partial pooling is used only between the local "
            "long time series and the local short time series; that local "
            "hierarchical relation is the TimeSeers-like model, and with "
            "transfer it is the Vangja + partial pooling + transfer model. "
            "Exact local-pair implementation and arm semantics will be "
            "discussed again after /explain."
        )
    return (
        "Partial pooling across all short series: **CONDITIONAL / TO CONFIRM "
        "AFTER /explain**. If the approved target scope has one shared city "
        "context for all short series, partial pooling must be used across all "
        "short series in a joint panel plus transfer from that shared context; "
        "TimeSeers-like is that panel without transfer. If the scope spans "
        "multiple cities with city-specific local temperature contexts, no "
        "cross-city partial pooling is applied and partial pooling is used "
        "only between each local long series and local short series (the "
        "local TimeSeers-like model; with transfer, Vangja + partial pooling + "
        "transfer). Confirm single-city vs multi-city scope after /explain."
    )


def format_scaling_statement(spec: DatasetSpec) -> str:
    return (
        f"Proposed scaling: {spec.scaling}. Target scalers use only the "
        "training window (dates <= origin-1); context scalers use only the "
        "historical context ending at origin-1; no test horizon value enters "
        "scaling. Time is normalised with shared `t_scale_params` over the "
        "context window and inherited by the target fit. Forecasts are "
        "inverse-scaled to original units for plots, tables and metrics, and "
        "baselines/metrics use original target units. Rationale for `maxabs`: "
        "it preserves the physical zero/sign reference for additive models and "
        "the UniformConstant/intercept priors, while individual scaling makes "
        "units of very different magnitudes comparable without letting large "
        "units dominate. `minmax` would shift each series by its training "
        "minimum, and z-scoring would centre at the mean and change the prior/"
        "amplitude semantics. Transform: "
        f"{spec.transform}. Why/where: see the dataset's `## Data scaling and "
        "justification` section (`next_loop/design/" + spec.slug + "_DESIGN.md`) and `DESIGN_COMMON.md`; "
        "this rationale must also be carried into the paper appendix."
    )
