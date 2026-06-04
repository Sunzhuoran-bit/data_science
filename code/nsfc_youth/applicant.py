from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nsfc_youth.data import (
    COL_AGE,
    COL_APPLY_YEAR,
    COL_BIRTH_DATE,
    COL_BIRTH_YEAR,
    COL_DEGREE,
    COL_DISCIPLINE,
    COL_GENDER,
    COL_IS_985,
    COL_NAME,
    COL_PROVINCE,
    COL_REGION,
    COL_SUCCESS,
    COL_TITLE,
    COL_UNIT,
    DataValidationError,
)

COL_APPLICANT_ID = "applicant_id"
COL_APPLICATION_ORDER = "application_order"
COL_IS_FIRST_APPLICATION = "is_first_application"
COL_IS_REPEAT_APPLICATION = "is_repeat_application"
COL_APPLICATION_COUNT = "application_count"
COL_APPROVED_ORDER = "approved_application_order"
COL_EVENT = "event"
COL_DURATION = "duration"
COL_CENSORED = "censored"
COL_FIRST_APPLY_YEAR = "first_apply_year"
COL_LAST_APPLY_YEAR = "last_apply_year"
COL_FIRST_AGE = "first_age"
COL_LAST_AGE = "last_age"
COL_FIRST_TITLE = "first_title"
COL_FIRST_DEGREE = "first_degree"
COL_FIRST_UNIT = "first_unit"
COL_FIRST_IS_985 = "first_is_985"
COL_FIRST_PROVINCE = "first_province"
COL_FIRST_REGION = "first_region"


@dataclass(frozen=True)
class ApplicantTables:
    project_level: pd.DataFrame
    applicant_level: pd.DataFrame
    application_count_distribution: pd.DataFrame
    first_nonfirst_yearly: pd.DataFrame
    attempt_success_rate_yearly: pd.DataFrame
    age_cutoff_funding_rate: pd.DataFrame


def build_applicant_tables(df: pd.DataFrame) -> ApplicantTables:
    project_level = add_application_order(df)
    applicant_level = build_applicant_level(project_level)
    return ApplicantTables(
        project_level=project_level,
        applicant_level=applicant_level,
        application_count_distribution=build_application_count_distribution(applicant_level),
        first_nonfirst_yearly=build_first_nonfirst_yearly(project_level),
        attempt_success_rate_yearly=build_attempt_success_rate_yearly(project_level),
        age_cutoff_funding_rate=build_age_cutoff_funding_rate(applicant_level),
    )


def add_application_order(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_source_row"] = np.arange(len(out))
    keys = [COL_NAME, COL_BIRTH_DATE]
    people = out[keys].drop_duplicates().sort_values(keys, kind="mergesort").reset_index(drop=True)
    people[COL_APPLICANT_ID] = [f"A{i:05d}" for i in range(1, len(people) + 1)]
    out = out.merge(people, on=keys, how="left", validate="many_to_one")
    out = out.sort_values(
        [COL_APPLICANT_ID, COL_APPLY_YEAR, "_source_row"], kind="mergesort"
    ).reset_index(drop=True)
    out[COL_APPLICATION_ORDER] = out.groupby(COL_APPLICANT_ID).cumcount() + 1
    out[COL_IS_FIRST_APPLICATION] = (out[COL_APPLICATION_ORDER] == 1).astype(int)
    out[COL_IS_REPEAT_APPLICATION] = (out[COL_APPLICATION_ORDER] > 1).astype(int)
    out = out.sort_values("_source_row", kind="mergesort").drop(columns=["_source_row"])
    return out.reset_index(drop=True)


def build_applicant_level(project_level: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    ordered = project_level.sort_values(
        [COL_APPLICANT_ID, COL_APPLY_YEAR, COL_APPLICATION_ORDER], kind="mergesort"
    )
    for applicant_id, group in ordered.groupby(COL_APPLICANT_ID, sort=True):
        first = group.iloc[0]
        last = group.iloc[-1]
        approvals = group[group[COL_SUCCESS] == 1]
        event = int(not approvals.empty)
        approved_order = int(approvals.iloc[0][COL_APPLICATION_ORDER]) if event else pd.NA
        application_count = int(group[COL_APPLICATION_ORDER].max())
        duration = approved_order if event else application_count
        rows.append(
            {
                COL_APPLICANT_ID: applicant_id,
                COL_NAME: first[COL_NAME],
                COL_BIRTH_DATE: first[COL_BIRTH_DATE],
                COL_BIRTH_YEAR: int(first[COL_BIRTH_YEAR]),
                COL_GENDER: first[COL_GENDER],
                COL_APPLICATION_COUNT: application_count,
                COL_APPROVED_ORDER: approved_order,
                COL_EVENT: event,
                COL_DURATION: int(duration),
                COL_CENSORED: int(event == 0),
                COL_FIRST_APPLY_YEAR: int(first[COL_APPLY_YEAR]),
                COL_LAST_APPLY_YEAR: int(last[COL_APPLY_YEAR]),
                COL_FIRST_AGE: int(first[COL_AGE]),
                COL_LAST_AGE: int(last[COL_AGE]),
                COL_FIRST_TITLE: _first_value(group[COL_TITLE]),
                COL_FIRST_DEGREE: _first_value(group[COL_DEGREE]),
                COL_FIRST_UNIT: _first_value(group[COL_UNIT]),
                COL_FIRST_IS_985: int(first[COL_IS_985]),
                COL_FIRST_PROVINCE: first[COL_PROVINCE],
                COL_FIRST_REGION: first[COL_REGION],
                COL_DISCIPLINE: first[COL_DISCIPLINE],
            }
        )
    return pd.DataFrame(rows)


def _first_value(series: pd.Series) -> object:
    valid = series.dropna()
    if valid.empty:
        return "未填/缺失"
    value = valid.iloc[0]
    return value if str(value).strip() else "未填/缺失"


def build_application_count_distribution(applicant_level: pd.DataFrame) -> pd.DataFrame:
    total = (
        applicant_level.groupby(COL_APPLICATION_COUNT, sort=True)
        .agg(applicants=(COL_APPLICANT_ID, "size"), approved=(COL_EVENT, "sum"))
        .reset_index()
        .rename(columns={COL_APPLICATION_COUNT: "application_count"})
    )
    total["applicant_share"] = total["applicants"] / total["applicants"].sum()
    total["approved_share"] = total["approved"] / total["approved"].sum()
    total["applicant_share_pct"] = total["applicant_share"] * 100
    total["approved_share_pct"] = total["approved_share"] * 100
    return total


def build_first_nonfirst_yearly(project_level: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        project_level.groupby([COL_APPLY_YEAR, COL_IS_FIRST_APPLICATION], sort=True)
        .agg(apply_count=(COL_SUCCESS, "size"), approve_count=(COL_SUCCESS, "sum"))
        .reset_index()
    )
    grouped["funding_rate"] = grouped["approve_count"] / grouped["apply_count"]
    grouped["funding_rate_pct"] = grouped["funding_rate"] * 100
    grouped["applicant_type"] = grouped[COL_IS_FIRST_APPLICATION].map(
        {1: "首次申请者", 0: "非首次申请者"}
    )

    overall = (
        project_level.groupby(COL_APPLY_YEAR, sort=True)
        .agg(apply_count=(COL_SUCCESS, "size"), approve_count=(COL_SUCCESS, "sum"))
        .reset_index()
    )
    overall["funding_rate"] = overall["approve_count"] / overall["apply_count"]
    overall["funding_rate_pct"] = overall["funding_rate"] * 100
    overall[COL_IS_FIRST_APPLICATION] = pd.NA
    overall["applicant_type"] = "整体申请者"

    return pd.concat([grouped, overall], ignore_index=True, sort=False)


def build_attempt_success_rate_yearly(
    project_level: pd.DataFrame,
    start_year: int = 2007,
    end_year: int = 2023,
    max_order: int = 5,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in range(start_year, end_year + 1):
        year_data = project_level[project_level[COL_APPLY_YEAR] == year]
        for order in range(1, max_order + 1):
            subset = year_data[year_data[COL_APPLICATION_ORDER] == order]
            rows.append(
                _funding_rate_row(
                    year=year,
                    series=f"第{order}次",
                    application_order=order,
                    subset=subset,
                )
            )
        rows.append(
            _funding_rate_row(
                year=year,
                series="当年资助率",
                application_order=pd.NA,
                subset=year_data,
            )
        )
    return pd.DataFrame(rows)


def _funding_rate_row(
    year: int,
    series: str,
    application_order: object,
    subset: pd.DataFrame,
) -> dict[str, object]:
    apply_count = int(len(subset))
    approve_count = int(subset[COL_SUCCESS].sum()) if apply_count else 0
    rate = approve_count / apply_count if apply_count else np.nan
    return {
        COL_APPLY_YEAR: year,
        "series": series,
        COL_APPLICATION_ORDER: application_order,
        "apply_count": apply_count,
        "approve_count": approve_count,
        "funding_rate": rate,
        "funding_rate_pct": rate * 100 if not np.isnan(rate) else np.nan,
    }


def build_age_cutoff_funding_rate(applicant_level: pd.DataFrame) -> pd.DataFrame:
    years = range(
        int(applicant_level[COL_FIRST_APPLY_YEAR].min()),
        int(applicant_level[COL_FIRST_APPLY_YEAR].max()) + 1,
    )
    rows: list[dict[str, object]] = []
    for year in years:
        male_birth_year = year - 35
        female_birth_year = year - (35 if year < 2011 else 40)
        for gender, birth_year in [("男", male_birth_year), ("女", female_birth_year)]:
            subset = applicant_level[
                (applicant_level[COL_GENDER] == gender)
                & (applicant_level[COL_BIRTH_YEAR] == birth_year)
            ]
            rows.append(_age_cutoff_row(year, gender, subset))
        combined = applicant_level[
            ((applicant_level[COL_GENDER] == "男") & (applicant_level[COL_BIRTH_YEAR] == male_birth_year))
            | (
                (applicant_level[COL_GENDER] == "女")
                & (applicant_level[COL_BIRTH_YEAR] == female_birth_year)
            )
        ]
        rows.append(_age_cutoff_row(year, "全体", combined))
    return pd.DataFrame(rows)


def _age_cutoff_row(year: int, gender: str, subset: pd.DataFrame) -> dict[str, object]:
    applicant_count = int(len(subset))
    approve_count = int(subset[COL_EVENT].sum()) if applicant_count else 0
    rate = approve_count / applicant_count if applicant_count >= 3 else np.nan
    return {
        COL_APPLY_YEAR: year,
        COL_GENDER: gender,
        "applicant_count": applicant_count,
        "approve_count": approve_count,
        "funding_rate": rate,
        "funding_rate_pct": rate * 100 if not np.isnan(rate) else np.nan,
    }


def validate_applicant_tables(tables: ApplicantTables) -> None:
    applicants = tables.applicant_level
    if len(applicants) != 15173:
        raise DataValidationError(f"Expected 15,173 applicants, got {len(applicants):,}.")
    approved = int(applicants[COL_EVENT].sum())
    if approved != 8673:
        raise DataValidationError(f"Expected 8,673 approved applicants, got {approved:,}.")
    if int((applicants[COL_APPROVED_ORDER].notna()).sum()) != 8673:
        raise DataValidationError("Approved order count should match approved applicants.")
    if int((applicants[COL_EVENT] > 1).sum()) != 0:
        raise DataValidationError("Applicant event indicator must be binary.")
    expected_distribution = {
        1: (7901, 4971),
        2: (3552, 2046),
        3: (1885, 965),
        4: (876, 381),
        5: (479, 169),
        6: (257, 81),
        7: (125, 41),
        8: (54, 11),
        9: (25, 4),
        10: (7, 0),
        11: (11, 4),
        14: (1, 0),
    }
    dist = tables.application_count_distribution.set_index("application_count")
    for count, (expected_applicants, expected_approved) in expected_distribution.items():
        actual = dist.loc[count]
        if int(actual["applicants"]) != expected_applicants:
            raise DataValidationError(
                f"Application count {count} applicants expected {expected_applicants}, "
                f"got {int(actual['applicants'])}."
            )
        if int(actual["approved"]) != expected_approved:
            raise DataValidationError(
                f"Application count {count} approvals expected {expected_approved}, "
                f"got {int(actual['approved'])}."
            )


def save_applicant_outputs(tables: ApplicantTables, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables.project_level.to_csv(output / "project_level_with_applicants.csv", index=False, encoding="utf-8-sig")
    tables.applicant_level.to_csv(output / "applicant_level_clean.csv", index=False, encoding="utf-8-sig")
    tables.application_count_distribution.to_csv(
        output / "applicant_application_count_distribution.csv", index=False, encoding="utf-8-sig"
    )
    tables.first_nonfirst_yearly.to_csv(
        output / "first_nonfirst_yearly.csv", index=False, encoding="utf-8-sig"
    )
    tables.attempt_success_rate_yearly.to_csv(
        output / "attempt_success_rate_yearly.csv", index=False, encoding="utf-8-sig"
    )
    tables.age_cutoff_funding_rate.to_csv(
        output / "age_cutoff_funding_rate.csv", index=False, encoding="utf-8-sig"
    )

    with pd.ExcelWriter(output / "applicant_tables.xlsx") as writer:
        tables.applicant_level.to_excel(writer, sheet_name="applicant_level", index=False)
        tables.application_count_distribution.to_excel(
            writer, sheet_name="application_count", index=False
        )
        tables.first_nonfirst_yearly.to_excel(writer, sheet_name="first_nonfirst", index=False)
        tables.attempt_success_rate_yearly.to_excel(writer, sheet_name="attempt_success", index=False)
        tables.age_cutoff_funding_rate.to_excel(writer, sheet_name="age_cutoff", index=False)
