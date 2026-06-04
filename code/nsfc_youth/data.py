from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


COL_CODE1 = "申请代码1"
COL_CODE2 = "申请代码2"
COL_PROJECT_NO = "项目批准号"
COL_UNIT = "依托单位"
COL_AMOUNT = "申请金额（按万元计）"
COL_NAME = "申请人姓名"
COL_BIRTH_DATE = "出生日期"
COL_GENDER = "性别"
COL_TITLE = "职称"
COL_DEGREE = "学位"
COL_PROVINCE = "依托单位所在省"
COL_BIRTH_YEAR = "出生年"
COL_APPLY_YEAR = "申请年"
COL_AGE = "年龄"
COL_IS_985 = "is_985"
COL_SUCCESS = "success"
COL_DISCIPLINE = "学科大类"
COL_REGION = "地区"

MAJOR_DISCIPLINE = {
    "A01": "基础数学",
    "A02": "基础数学",
    "A03": "基础数学",
    "A04": "应用数学",
    "A05": "应用数学",
    "A06": "应用数学",
}

REGION_ORDER = ["东部地区", "中部地区", "西部地区", "东北地区", "其他/未划分"]

REGION_BY_PROVINCE = {
    "北京": "东部地区",
    "天津": "东部地区",
    "河北": "东部地区",
    "上海": "东部地区",
    "江苏": "东部地区",
    "浙江": "东部地区",
    "福建": "东部地区",
    "山东": "东部地区",
    "广东": "东部地区",
    "海南": "东部地区",
    "山西": "中部地区",
    "安徽": "中部地区",
    "江西": "中部地区",
    "河南": "中部地区",
    "湖北": "中部地区",
    "湖南": "中部地区",
    "内蒙古": "西部地区",
    "广西": "西部地区",
    "重庆": "西部地区",
    "四川": "西部地区",
    "贵州": "西部地区",
    "云南": "西部地区",
    "西藏": "西部地区",
    "陕西": "西部地区",
    "甘肃": "西部地区",
    "青海": "西部地区",
    "宁夏": "西部地区",
    "新疆": "西部地区",
    "辽宁": "东北地区",
    "吉林": "东北地区",
    "黑龙江": "东北地区",
}

EXPECTED_YEARLY_APPLY = {
    1998: 104,
    1999: 104,
    2000: 83,
    2001: 65,
    2002: 85,
    2003: 97,
    2004: 113,
    2005: 139,
    2006: 202,
    2007: 279,
    2008: 430,
    2009: 619,
    2010: 901,
    2011: 1397,
    2012: 1655,
    2013: 1777,
    2014: 1897,
    2015: 1830,
    2016: 1822,
    2017: 2015,
    2018: 2071,
    2019: 2279,
    2020: 2275,
    2021: 2403,
    2022: 2569,
    2023: 2627,
}

EXPECTED_YEARLY_APPROVE = {
    1998: 40,
    1999: 38,
    2000: 38,
    2001: 31,
    2002: 34,
    2003: 36,
    2004: 43,
    2005: 53,
    2006: 71,
    2007: 84,
    2008: 140,
    2009: 170,
    2010: 289,
    2011: 454,
    2012: 512,
    2013: 575,
    2014: 608,
    2015: 587,
    2016: 543,
    2017: 598,
    2018: 598,
    2019: 606,
    2020: 560,
    2021: 630,
    2022: 658,
    2023: 677,
}


class DataValidationError(AssertionError):
    """Raised when reproduced statistics diverge from the paper data."""


@dataclass(frozen=True)
class Section2Tables:
    yearly: pd.DataFrame
    discipline_yearly: pd.DataFrame
    gender_yearly: pd.DataFrame
    is985_yearly: pd.DataFrame
    is985_gender_yearly: pd.DataFrame
    age: pd.DataFrame
    age_gender: pd.DataFrame
    gender_total: pd.DataFrame
    is985_total: pd.DataFrame
    discipline_total: pd.DataFrame


def load_project_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(path, keep_default_na=False)
    df.columns = [str(col).strip() for col in df.columns]

    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    required = [
        COL_CODE1,
        COL_CODE2,
        COL_PROJECT_NO,
        COL_UNIT,
        COL_AMOUNT,
        COL_NAME,
        COL_BIRTH_DATE,
        COL_GENDER,
        COL_TITLE,
        COL_DEGREE,
        COL_PROVINCE,
        COL_BIRTH_YEAR,
        COL_APPLY_YEAR,
        COL_AGE,
        COL_IS_985,
        COL_SUCCESS,
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    numeric_columns = [COL_BIRTH_YEAR, COL_APPLY_YEAR, COL_AGE, COL_IS_985, COL_SUCCESS]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    df[COL_GENDER] = df[COL_GENDER].replace({"男 ": "男", "女 ": "女"})
    df[COL_DISCIPLINE] = (
        df[COL_CODE1].astype(str).str.extract(r"^(A\d{2})", expand=False).map(MAJOR_DISCIPLINE)
    )
    df[COL_DISCIPLINE] = df[COL_DISCIPLINE].fillna("其他")
    df[COL_REGION] = df[COL_PROVINCE].map(REGION_BY_PROVINCE).fillna("其他/未划分")
    return df


def _summary(grouped: pd.core.groupby.DataFrameGroupBy) -> pd.DataFrame:
    out = grouped.agg(apply_count=(COL_SUCCESS, "size"), approve_count=(COL_SUCCESS, "sum"))
    out["funding_rate"] = out["approve_count"] / out["apply_count"]
    out["funding_rate_pct"] = out["funding_rate"] * 100
    return out.reset_index()


def build_section2_tables(df: pd.DataFrame) -> Section2Tables:
    yearly = _summary(df.groupby(COL_APPLY_YEAR, sort=True))
    discipline_yearly = _summary(df.groupby([COL_APPLY_YEAR, COL_DISCIPLINE], sort=True))
    gender_yearly = _summary(df.groupby([COL_APPLY_YEAR, COL_GENDER], sort=True))
    is985_yearly = _summary(df.groupby([COL_APPLY_YEAR, COL_IS_985], sort=True))
    is985_gender_yearly = _summary(df.groupby([COL_APPLY_YEAR, COL_IS_985, COL_GENDER], sort=True))
    age = _summary(df.groupby(COL_AGE, sort=True))
    age_gender = _summary(df.groupby([COL_AGE, COL_GENDER], sort=True))
    gender_total = _summary(df.groupby(COL_GENDER, sort=True))
    is985_total = _summary(df.groupby(COL_IS_985, sort=True))
    discipline_total = _summary(df.groupby(COL_DISCIPLINE, sort=True))

    return Section2Tables(
        yearly=yearly,
        discipline_yearly=discipline_yearly,
        gender_yearly=gender_yearly,
        is985_yearly=is985_yearly,
        is985_gender_yearly=is985_gender_yearly,
        age=age,
        age_gender=age_gender,
        gender_total=gender_total,
        is985_total=is985_total,
        discipline_total=discipline_total,
    )


def validate_section2(df: pd.DataFrame, tables: Section2Tables) -> None:
    if len(df) != 29838:
        raise DataValidationError(f"Expected 29,838 rows, got {len(df):,}.")
    if int(df[COL_SUCCESS].sum()) != 8673:
        raise DataValidationError(f"Expected 8,673 approvals, got {int(df[COL_SUCCESS].sum()):,}.")

    yearly = tables.yearly.set_index(COL_APPLY_YEAR)
    for year, expected in EXPECTED_YEARLY_APPLY.items():
        actual = int(yearly.loc[year, "apply_count"])
        if actual != expected:
            raise DataValidationError(f"{year} apply count expected {expected}, got {actual}.")
    for year, expected in EXPECTED_YEARLY_APPROVE.items():
        actual = int(yearly.loc[year, "approve_count"])
        if actual != expected:
            raise DataValidationError(f"{year} approval count expected {expected}, got {actual}.")

    _assert_total(tables.gender_total, COL_GENDER, "男", 15101, 5272)
    _assert_total(tables.gender_total, COL_GENDER, "女", 14737, 3401)
    _assert_total(tables.is985_total, COL_IS_985, 0, 23830, 5762)
    _assert_total(tables.is985_total, COL_IS_985, 1, 6008, 2911)
    _assert_total(tables.discipline_total, COL_DISCIPLINE, "基础数学", 15371, 4587)
    _assert_total(tables.discipline_total, COL_DISCIPLINE, "应用数学", 14467, 4086)

    age_index = tables.age.set_index(COL_AGE)
    if int(age_index.loc[32, "apply_count"]) != 3968:
        raise DataValidationError("Age 32 application count should be 3,968.")
    if int(age_index.loc[31, "approve_count"]) != 1332:
        raise DataValidationError("Age 31 approval count should be 1,332.")


def _assert_total(
    table: pd.DataFrame,
    key_column: str,
    key_value: object,
    expected_apply: int,
    expected_approve: int,
) -> None:
    row = table.loc[table[key_column] == key_value]
    if row.empty:
        raise DataValidationError(f"Missing total row for {key_column}={key_value!r}.")
    apply_count = int(row.iloc[0]["apply_count"])
    approve_count = int(row.iloc[0]["approve_count"])
    if apply_count != expected_apply or approve_count != expected_approve:
        raise DataValidationError(
            f"{key_column}={key_value!r} expected ({expected_apply}, {expected_approve}), "
            f"got ({apply_count}, {approve_count})."
        )


def save_tables(tables: Section2Tables, output_dir: str | Path) -> None:
    output = Path(output_dir)
    tables_dir = output / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    yearly = tables.yearly.copy()
    yearly["funding_rate_pct"] = yearly["funding_rate_pct"].round(1)
    yearly.to_csv(tables_dir / "table_01_yearly_summary.csv", index=False, encoding="utf-8-sig")
    yearly.to_excel(tables_dir / "table_01_yearly_summary.xlsx", index=False)

    tables.gender_total.to_csv(tables_dir / "gender_total.csv", index=False, encoding="utf-8-sig")
    tables.is985_total.to_csv(tables_dir / "is985_total.csv", index=False, encoding="utf-8-sig")
    tables.discipline_total.to_csv(
        tables_dir / "discipline_total.csv", index=False, encoding="utf-8-sig"
    )


def build_region_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = _summary(df.groupby(COL_REGION, sort=False))
    summary[COL_REGION] = pd.Categorical(summary[COL_REGION], categories=REGION_ORDER, ordered=True)
    summary = summary.sort_values(COL_REGION).reset_index(drop=True)
    summary[COL_REGION] = summary[COL_REGION].astype(str)
    return summary


def build_province_summary(df: pd.DataFrame, min_apply_count: int = 100) -> pd.DataFrame:
    summary = _summary(df.groupby([COL_REGION, COL_PROVINCE], sort=True))
    summary = summary[summary["apply_count"] >= min_apply_count].copy()
    summary = summary.sort_values("funding_rate", ascending=False).reset_index(drop=True)
    return summary


def save_processed_outputs(df: pd.DataFrame, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    region_summary = build_region_summary(df)
    province_summary = build_province_summary(df)

    columns = [
        COL_CODE1,
        COL_UNIT,
        COL_NAME,
        COL_GENDER,
        COL_PROVINCE,
        COL_REGION,
        COL_APPLY_YEAR,
        COL_AGE,
        COL_IS_985,
        COL_SUCCESS,
        COL_DISCIPLINE,
    ]
    optional_columns = [
        "applicant_id",
        "application_order",
        "is_first_application",
        "is_repeat_application",
    ]
    columns.extend([col for col in optional_columns if col in df.columns])
    df[columns].to_csv(output / "project_level_clean.csv", index=False, encoding="utf-8-sig")
    region_summary.to_csv(output / "region_summary.csv", index=False, encoding="utf-8-sig")
    province_summary.to_csv(output / "province_summary_min100.csv", index=False, encoding="utf-8-sig")
