from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nsfc_youth.applicant import (
    COL_APPLICANT_ID,
    COL_APPLICATION_ORDER,
    COL_DURATION,
    COL_EVENT,
    COL_FIRST_APPLY_YEAR,
)
from nsfc_youth.data import COL_APPLY_YEAR


@dataclass(frozen=True)
class SurvivalOutputs:
    km_overall: pd.DataFrame
    km_by_gender: pd.DataFrame
    km_by_985: pd.DataFrame
    km_by_region: pd.DataFrame
    km_by_period: pd.DataFrame
    summary_by_group: pd.DataFrame
    paper_table_03_first_year_distribution: pd.DataFrame
    paper_table_04_first_year_km: pd.DataFrame
    paper_table_05_overall_year_distribution: pd.DataFrame
    paper_table_06_overall_year_km: pd.DataFrame
    paper_table_07_all_applicants_km: pd.DataFrame
    gw_tests: pd.DataFrame


def build_survival_outputs(applicant_level: pd.DataFrame, project_level: pd.DataFrame) -> SurvivalOutputs:
    applicant_level = applicant_level.copy()
    applicant_level["period"] = applicant_level[COL_FIRST_APPLY_YEAR].map(period_label)

    km_overall = add_group(kaplan_meier(applicant_level), "全体", "overall")
    km_by_gender = curves_by_group(applicant_level, "性别", "gender")
    km_by_985 = curves_by_group(applicant_level, "first_is_985", "first_is_985")
    km_by_region = curves_by_group(applicant_level, "first_region", "first_region")
    km_by_period = curves_by_group(
        applicant_level[applicant_level["period"].notna()].copy(), "period", "period"
    )

    summary_frames = [
        summarize_by_group(applicant_level, "性别", "gender"),
        summarize_by_group(applicant_level, "first_is_985", "first_is_985"),
        summarize_by_group(applicant_level, "first_region", "first_region"),
        summarize_by_group(applicant_level[applicant_level["period"].notna()], "period", "period"),
    ]
    summary_by_group = pd.concat(summary_frames, ignore_index=True)

    table_03 = yearly_cycle_distribution(
        applicant_level,
        years=range(2011, 2024),
        cohort="first_year",
        max_display=6,
    )
    table_04 = yearly_km_summary(
        applicant_level,
        years=range(1998, 2024),
        cohort="first_year",
        quantiles=(0.25, 0.50, 0.60, 0.75),
        include_direct_means=True,
    )
    table_05 = yearly_cycle_distribution(
        applicant_level,
        years=range(2011, 2024),
        cohort="active_year",
        max_display=6,
        project_level=project_level,
    )
    table_06 = yearly_km_summary(
        applicant_level,
        years=range(1998, 2024),
        cohort="active_year",
        quantiles=(0.25, 0.40, 0.50, 0.60, 0.75),
        project_level=project_level,
    )
    table_07 = one_row_km_summary(
        applicant_level,
        quantiles=(0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80),
    )
    gw_tests = build_gw_tests(applicant_level, project_level)

    return SurvivalOutputs(
        km_overall=km_overall,
        km_by_gender=km_by_gender,
        km_by_985=km_by_985,
        km_by_region=km_by_region,
        km_by_period=km_by_period,
        summary_by_group=summary_by_group,
        paper_table_03_first_year_distribution=table_03,
        paper_table_04_first_year_km=table_04,
        paper_table_05_overall_year_distribution=table_05,
        paper_table_06_overall_year_km=table_06,
        paper_table_07_all_applicants_km=table_07,
        gw_tests=gw_tests,
    )


def period_label(year: int) -> str | None:
    year = int(year)
    if 1998 <= year <= 2002:
        return "1998-2002"
    if 2003 <= year <= 2007:
        return "2003-2007"
    if 2008 <= year <= 2012:
        return "2008-2012"
    if 2013 <= year <= 2017:
        return "2013-2017"
    return None


def kaplan_meier(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "duration",
                "at_risk",
                "events",
                "censored",
                "conditional_success",
                "survival",
                "success_probability",
            ]
        )
    durations = df[COL_DURATION].astype(int).to_numpy()
    events = df[COL_EVENT].astype(int).to_numpy()
    rows = [
        {
            "duration": 0,
            "at_risk": int(len(df)),
            "events": 0,
            "censored": 0,
            "conditional_success": 0.0,
            "survival": 1.0,
            "success_probability": 0.0,
        }
    ]
    survival = 1.0
    for duration in sorted(np.unique(durations)):
        at_risk = int((durations >= duration).sum())
        event_count = int(((durations == duration) & (events == 1)).sum())
        censored_count = int(((durations == duration) & (events == 0)).sum())
        conditional_success = event_count / at_risk if at_risk else 0.0
        survival *= 1 - conditional_success
        rows.append(
            {
                "duration": int(duration),
                "at_risk": at_risk,
                "events": event_count,
                "censored": censored_count,
                "conditional_success": conditional_success,
                "survival": survival,
                "success_probability": 1 - survival,
            }
        )
    return pd.DataFrame(rows)


def curves_by_group(df: pd.DataFrame, group_col: str, group_type: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for group, subset in df.dropna(subset=[group_col]).groupby(group_col, sort=True):
        frames.append(add_group(kaplan_meier(subset), group, group_type))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def add_group(km: pd.DataFrame, group: object, group_type: str) -> pd.DataFrame:
    out = km.copy()
    out["group_type"] = group_type
    out["group"] = str(group)
    return out


def summarize_by_group(df: pd.DataFrame, group_col: str, group_type: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group, subset in df.dropna(subset=[group_col]).groupby(group_col, sort=True):
        km = kaplan_meier(subset)
        rows.append(
            {
                "group_type": group_type,
                "group": str(group),
                "applicants": int(len(subset)),
                "events": int(subset[COL_EVENT].sum()),
                "censored": int((subset[COL_EVENT] == 0).sum()),
                "event_rate_pct": float(subset[COL_EVENT].mean() * 100),
                "km_mean": km_mean(km),
                "q25": km_quantile(km, 0.25),
                "q50": km_quantile(km, 0.50),
                "q60": km_quantile(km, 0.60),
                "q75": km_quantile(km, 0.75),
            }
        )
    return pd.DataFrame(rows)


def km_mean(km: pd.DataFrame) -> float:
    if km.empty:
        return float("nan")
    curve = km.sort_values("duration")
    durations = curve["duration"].astype(int).tolist()
    survival = curve["survival"].astype(float).tolist()
    total = 0.0
    for idx in range(1, len(durations)):
        width = durations[idx] - durations[idx - 1]
        total += survival[idx - 1] * width
    return total


def km_quantile(km: pd.DataFrame, q: float) -> float:
    if km.empty:
        return float("nan")
    threshold = 1 - q
    reached = km[(km["duration"] > 0) & (km["survival"] <= threshold)]
    if reached.empty:
        return float("nan")
    return float(reached.iloc[0]["duration"])


def direct_mean_duration(subset: pd.DataFrame, censored_plus_one: bool) -> float:
    if subset.empty:
        return float("nan")
    duration = subset[COL_DURATION].astype(float).copy()
    if censored_plus_one:
        duration = duration + (subset[COL_EVENT].astype(int) == 0).astype(float)
    return float(duration.mean())


def yearly_cycle_distribution(
    applicant_level: pd.DataFrame,
    years: range,
    cohort: str,
    max_display: int,
    project_level: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    labels = _cycle_labels(max_display)
    for year in years:
        subset = cohort_subset(applicant_level, year, cohort, project_level)
        row: dict[str, object] = {"year": year, "applicants": int(len(subset))}
        counts = {label: 0 for label in labels}
        for _, applicant in subset.iterrows():
            duration = int(applicant[COL_DURATION])
            event = int(applicant[COL_EVENT])
            label = str(duration) if event else f"{duration}+"
            if duration > max_display:
                label = f"{max_display}+" if not event else str(max_display)
            if label in counts:
                counts[label] += 1
        for label in labels:
            row[label] = counts[label] / len(subset) if len(subset) else np.nan
            row[f"{label}_pct"] = row[label] * 100 if len(subset) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _cycle_labels(max_display: int) -> list[str]:
    labels: list[str] = []
    for duration in range(1, max_display + 1):
        labels.append(str(duration))
        labels.append(f"{duration}+")
    return labels


def yearly_km_summary(
    applicant_level: pd.DataFrame,
    years: range,
    cohort: str,
    quantiles: tuple[float, ...],
    project_level: pd.DataFrame | None = None,
    include_direct_means: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in years:
        subset = cohort_subset(applicant_level, year, cohort, project_level)
        km = kaplan_meier(subset)
        row: dict[str, object] = {
            "year": year,
            "applicants": int(len(subset)),
            "km_mean": km_mean(km),
        }
        if include_direct_means:
            row["direct_mean_censored_as_k"] = direct_mean_duration(subset, censored_plus_one=False)
            row["direct_mean_censored_as_k_plus_1"] = direct_mean_duration(
                subset, censored_plus_one=True
            )
        for q in quantiles:
            row[f"q{int(q * 100)}"] = km_quantile(km, q)
        rows.append(row)
    return pd.DataFrame(rows)


def one_row_km_summary(applicant_level: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    km = kaplan_meier(applicant_level)
    row: dict[str, object] = {
        "applicants": int(len(applicant_level)),
        "events": int(applicant_level[COL_EVENT].sum()),
        "km_mean": km_mean(km),
    }
    for q in quantiles:
        row[f"q{int(q * 100)}"] = km_quantile(km, q)
    return pd.DataFrame([row])


def cohort_subset(
    applicant_level: pd.DataFrame,
    year: int,
    cohort: str,
    project_level: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if cohort == "first_year":
        return applicant_level[applicant_level[COL_FIRST_APPLY_YEAR] == year].copy()
    if cohort == "active_year":
        if project_level is None:
            raise ValueError("project_level is required for active_year cohort.")
        ids = project_level.loc[project_level[COL_APPLY_YEAR] == year, COL_APPLICANT_ID].drop_duplicates()
        return applicant_level[applicant_level[COL_APPLICANT_ID].isin(ids)].copy()
    raise ValueError(f"Unknown cohort: {cohort}")


def build_gw_tests(applicant_level: pd.DataFrame, project_level: pd.DataFrame) -> pd.DataFrame:
    df = applicant_level.copy()
    df["period"] = df[COL_FIRST_APPLY_YEAR].map(period_label)
    rows: list[dict[str, object]] = []

    period_df = df[df["period"].notna()].copy()
    rows.append(_test_row(period_df, "period_all", "period", "wilcoxon"))
    rows.append(_test_row(df, "gender", "性别", "wilcoxon"))
    rows.append(_test_row(df, "first_is_985", "first_is_985", "wilcoxon"))
    rows.append(_test_row(df, "first_region", "first_region", "wilcoxon"))
    rows.append(_test_row(period_df, "period_all_logrank", "period", "logrank"))

    period_order = ["1998-2002", "2003-2007", "2008-2012", "2013-2017"]
    for left, right in zip(period_order[:-1], period_order[1:], strict=True):
        pair = period_df[period_df["period"].isin([left, right])]
        rows.append(_test_row(pair, f"{left} vs {right}", "period", "wilcoxon"))

    for year in range(2007, 2019):
        rows.append(first_vs_repeat_row(df, project_level, year))
    return pd.DataFrame(rows)


def _test_row(df: pd.DataFrame, comparison: str, group_col: str, weight: str) -> dict[str, object]:
    try:
        result = weighted_logrank(df, group_col, weight=weight)
        return {
            "comparison": comparison,
            "group_col": group_col,
            "weight": weight,
            "groups": ";".join(map(str, result["groups"])),
            "statistic": result["statistic"],
            "df": result["df"],
            "p_value": result["p_value"],
        }
    except ValueError:
        return {
            "comparison": comparison,
            "group_col": group_col,
            "weight": weight,
            "groups": "",
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
        }


def first_vs_repeat_row(
    applicant_level: pd.DataFrame,
    project_level: pd.DataFrame,
    year: int,
) -> dict[str, object]:
    active = (
        project_level.loc[project_level[COL_APPLY_YEAR] == year, [COL_APPLICANT_ID, COL_APPLICATION_ORDER]]
        .sort_values([COL_APPLICANT_ID, COL_APPLICATION_ORDER], kind="mergesort")
        .drop_duplicates(COL_APPLICANT_ID, keep="first")
        .rename(columns={COL_APPLICATION_ORDER: "order_at_year"})
    )
    cohort = active.merge(applicant_level, on=COL_APPLICANT_ID, how="left", validate="one_to_one")
    cohort["year_group"] = np.where(cohort["order_at_year"] == 1, "新人", "老人")
    approved_order = pd.to_numeric(cohort.get("approved_application_order"), errors="coerce")
    order_at_year = cohort["order_at_year"].astype(int)
    total_count = cohort["application_count"].astype(int)
    cohort[COL_EVENT] = ((approved_order.notna()) & (approved_order >= order_at_year)).astype(int)
    cohort[COL_DURATION] = np.where(
        cohort[COL_EVENT] == 1,
        approved_order - order_at_year + 1,
        total_count - order_at_year + 1,
    ).astype(int)
    try:
        result = weighted_logrank(cohort, "year_group", weight="wilcoxon")
        p_value = result["p_value"]
        statistic = result["statistic"]
        df = result["df"]
    except ValueError:
        p_value = np.nan
        statistic = np.nan
        df = 0
    return {
        "comparison": f"{year} 新人 vs 老人",
        "group_col": "year_group",
        "weight": "wilcoxon",
        "groups": "新人;老人",
        "statistic": statistic,
        "df": df,
        "p_value": p_value,
    }


def weighted_logrank(df: pd.DataFrame, group_col: str, weight: str = "wilcoxon") -> dict[str, object]:
    use = df[[COL_DURATION, COL_EVENT, group_col]].dropna().copy()
    groups = sorted(use[group_col].astype(str).unique().tolist())
    if len(groups) < 2:
        raise ValueError("At least two groups are required.")
    use[group_col] = use[group_col].astype(str)
    durations = use[COL_DURATION].astype(int).to_numpy()
    events = use[COL_EVENT].astype(int).to_numpy()
    group_values = use[group_col].to_numpy()
    event_times = sorted(np.unique(durations[events == 1]))
    if not event_times:
        raise ValueError("No events available.")

    observed_minus_expected = np.zeros(len(groups), dtype=float)
    variance = np.zeros((len(groups), len(groups)), dtype=float)
    for time in event_times:
        at_risk = durations >= time
        event_mask = (durations == time) & (events == 1)
        n_total = int(at_risk.sum())
        d_total = int(event_mask.sum())
        if n_total <= 1 or d_total == 0:
            continue
        w = float(n_total if weight == "wilcoxon" else 1.0)
        risk_counts = np.array(
            [int((at_risk & (group_values == group)).sum()) for group in groups], dtype=float
        )
        event_counts = np.array(
            [int((event_mask & (group_values == group)).sum()) for group in groups], dtype=float
        )
        expected = risk_counts * d_total / n_total
        observed_minus_expected += w * (event_counts - expected)
        factor = w**2 * d_total * (n_total - d_total) / (n_total**2 * (n_total - 1))
        for i in range(len(groups)):
            for j in range(len(groups)):
                if i == j:
                    variance[i, j] += factor * risk_counts[i] * (n_total - risk_counts[i])
                else:
                    variance[i, j] -= factor * risk_counts[i] * risk_counts[j]

    vector = observed_minus_expected[:-1]
    matrix = variance[:-1, :-1]
    statistic = float(vector.T @ np.linalg.pinv(matrix) @ vector)
    degrees = len(groups) - 1
    return {
        "groups": groups,
        "statistic": statistic,
        "df": degrees,
        "p_value": chi_square_sf(statistic, degrees),
    }


def chi_square_sf(x: float, df: int) -> float:
    if not math.isfinite(x) or df <= 0:
        return float("nan")
    return gammaincc(df / 2, x / 2)


def gammaincc(a: float, x: float) -> float:
    if x < 0 or a <= 0:
        return float("nan")
    if x == 0:
        return 1.0
    if x < a + 1:
        return 1.0 - _gser(a, x)
    return _gcf(a, x)


def _gser(a: float, x: float) -> float:
    gln = math.lgamma(a)
    ap = a
    summation = 1.0 / a
    delta = summation
    for _ in range(1, 1000):
        ap += 1
        delta *= x / ap
        summation += delta
        if abs(delta) < abs(summation) * 1e-14:
            break
    return summation * math.exp(-x + a * math.log(x) - gln)


def _gcf(a: float, x: float) -> float:
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def save_survival_outputs(outputs: SurvivalOutputs, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    mapping = {
        "survival_km_overall.csv": outputs.km_overall,
        "survival_km_by_gender.csv": outputs.km_by_gender,
        "survival_km_by_985.csv": outputs.km_by_985,
        "survival_km_by_region.csv": outputs.km_by_region,
        "survival_km_by_period.csv": outputs.km_by_period,
        "survival_summary_by_group.csv": outputs.summary_by_group,
        "paper_table_03_first_year_distribution.csv": outputs.paper_table_03_first_year_distribution,
        "paper_table_04_first_year_km.csv": outputs.paper_table_04_first_year_km,
        "paper_table_05_overall_year_distribution.csv": outputs.paper_table_05_overall_year_distribution,
        "paper_table_06_overall_year_km.csv": outputs.paper_table_06_overall_year_km,
        "paper_table_07_all_applicants_km.csv": outputs.paper_table_07_all_applicants_km,
        "gw_test_results.csv": outputs.gw_tests,
    }
    for filename, table in mapping.items():
        table.to_csv(output / filename, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(output / "survival_tables.xlsx") as writer:
        for sheet_name, table in {
            "km_overall": outputs.km_overall,
            "summary_by_group": outputs.summary_by_group,
            "table03_first_year": outputs.paper_table_03_first_year_distribution,
            "table04_first_year_km": outputs.paper_table_04_first_year_km,
            "table05_overall_year": outputs.paper_table_05_overall_year_distribution,
            "table06_overall_km": outputs.paper_table_06_overall_year_km,
            "table07_all": outputs.paper_table_07_all_applicants_km,
            "gw_tests": outputs.gw_tests,
        }.items():
            table.to_excel(writer, sheet_name=sheet_name[:31], index=False)
