from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from nsfc_youth.applicant import (
    COL_APPLICANT_ID,
    COL_APPLICATION_COUNT,
    COL_APPLICATION_ORDER,
    COL_APPROVED_ORDER,
    COL_DURATION,
    COL_EVENT,
)
from nsfc_youth.data import (
    COL_AGE,
    COL_APPLY_YEAR,
    COL_DISCIPLINE,
    COL_GENDER,
    COL_IS_985,
    COL_PROVINCE,
    COL_REGION,
    Section2Tables,
    build_province_summary,
    build_region_summary,
)
from nsfc_youth.survival import kaplan_meier

BLACK = "#000000"
BLUE = "#0057ff"
RED = "#ff0000"
GRAY = "#5b5b5b"
GRID = "#d6d6d6"
AXIS = "#9a9a9a"


def render_large_python_figures(tables: Section2Tables, output_dir: str | Path, df=None) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_figure_01(tables, out_dir)
    plot_figure_02(tables, out_dir)
    plot_figure_03(tables, out_dir)
    plot_figure_04(tables, out_dir)
    plot_figure_05(tables, out_dir)
    plot_figure_06(tables, out_dir)
    plot_figure_07(tables, out_dir)
    if df is not None:
        plot_figure_08_region_summary(df, out_dir)
        plot_figure_09_province_rate(df, out_dir)
    return out_dir


def render_applicant_python_figures(applicant_tables, survival_outputs, output_dir: str | Path) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_math_figure_08_age_cutoff(applicant_tables.age_cutoff_funding_rate, out_dir)
    plot_math_figure_09_first_nonfirst(applicant_tables.first_nonfirst_yearly, out_dir)
    plot_stat_figure_01_overall_trend(applicant_tables.project_level, out_dir)
    plot_stat_figure_02_application_count_distribution(
        applicant_tables.application_count_distribution, out_dir
    )
    plot_math_figure_09_first_nonfirst(
        applicant_tables.first_nonfirst_yearly,
        out_dir,
        name="stat_figure_03_first_nonfirst_rate",
    )
    plot_stat_figure_04_attempt_success_rate(applicant_tables.attempt_success_rate_yearly, out_dir)
    plot_km_survival(survival_outputs.km_by_period, out_dir, "stat_figure_05_period_survival")
    plot_new_old_survival_panels(
        applicant_tables.applicant_level,
        applicant_tables.project_level,
        range(2005, 2013),
        out_dir,
        "stat_figure_06_new_old_survival_2005_2012",
    )
    plot_new_old_survival_panels(
        applicant_tables.applicant_level,
        applicant_tables.project_level,
        range(2013, 2021),
        out_dir,
        "stat_figure_07_new_old_survival_2013_2020",
    )
    plot_km_survival(survival_outputs.km_by_gender, out_dir, "innovation_km_gender")
    plot_km_survival(
        survival_outputs.km_by_985,
        out_dir,
        "innovation_km_985",
        label_map={"0": "非985", "1": "是985"},
    )
    plot_km_survival(
        survival_outputs.km_by_region,
        out_dir,
        "innovation_km_region",
        max_groups=5,
    )
    return out_dir


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


FONT_TICK = _font(28)
FONT_AXIS = _font(34)
FONT_LEGEND = _font(32)
FONT_TITLE = _font(40, bold=True)


def _new(size: tuple[int, int]) -> Image.Image:
    return Image.new("RGBA", size, "white")


def _save(image: Image.Image, output_dir: Path, name: str) -> None:
    image.convert("RGB").save(output_dir / f"{name}.png", quality=95)


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _rotated_text(
    image: Image.Image,
    xy: tuple[int, int],
    text: str,
    angle: int = 55,
    font: ImageFont.ImageFont = FONT_TICK,
) -> None:
    probe = Image.new("RGBA", (1, 1), (255, 255, 255, 0))
    probe_draw = ImageDraw.Draw(probe)
    box = probe_draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0] + 8
    height = box[3] - box[1] + 8
    temp = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(temp)
    draw.text((4 - box[0], 4 - box[1]), text, fill=BLACK, font=font)
    rotated = temp.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    image.alpha_composite(rotated, xy)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    width: int = 5,
    dash: int = 18,
    gap: int = 10,
) -> None:
    x1, y1 = start
    x2, y2 = end
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end_pos = min(pos + dash, length)
        draw.line(
            [(x1 + dx * pos, y1 + dy * pos), (x1 + dx * end_pos, y1 + dy * end_pos)],
            fill=color,
            width=width,
        )
        pos += dash + gap


def _marker(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    color: str,
    marker: str,
    size: int = 14,
) -> None:
    x, y = xy
    if marker == "s":
        draw.rectangle([x - size, y - size, x + size, y + size], fill=color)
    elif marker == "^":
        draw.polygon([(x, y - size - 2), (x - size, y + size), (x + size, y + size)], fill=color)
    elif marker == "D":
        draw.polygon([(x, y - size), (x - size, y), (x, y + size), (x + size, y)], fill=color)
    else:
        draw.ellipse([x - size, y - size, x + size, y + size], fill=color)


def _points(
    values: Iterable[float],
    years_or_x: list[int],
    plot: tuple[int, int, int, int],
    ymax: float,
) -> list[tuple[float, float] | None]:
    left, top, right, bottom = plot
    vals = list(values)
    step = (right - left) / (len(years_or_x) - 1) if len(years_or_x) > 1 else 0
    out: list[tuple[float, float] | None] = []
    for idx, value in enumerate(vals):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            out.append(None)
            continue
        x = left + idx * step
        y = bottom - float(value) / ymax * (bottom - top)
        out.append((x, y))
    return out


def _draw_line_series(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float] | None],
    color: str,
    marker: str,
    dashed: bool = False,
    width: int = 5,
) -> None:
    previous = None
    for point in points:
        if point is None:
            previous = None
            continue
        if previous is not None:
            if dashed:
                _draw_dashed_line(draw, previous, point, color, width=width)
            else:
                draw.line([previous, point], fill=color, width=width)
        previous = point
    for point in points:
        if point is not None:
            _marker(draw, point, color, marker)


def _axes(
    image: Image.Image,
    plot: tuple[int, int, int, int],
    left_max: float,
    right_max: float | None = None,
    left_step: float | None = None,
    right_step: float | None = None,
    left_percent: bool = False,
) -> ImageDraw.ImageDraw:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = plot
    left_step = left_step or left_max / 6
    for tick in np.arange(0, left_max + 0.0001, left_step):
        y = bottom - tick / left_max * (bottom - top)
        draw.line([(left, y), (right, y)], fill=GRID, width=3)
        label = f"{tick:.2f}%" if left_percent else f"{int(tick)}"
        tw, th = _text_size(draw, label, FONT_TICK)
        draw.text((left - tw - 18, y - th / 2), label, fill=BLACK, font=FONT_TICK)
    draw.line([(left, top), (left, bottom), (right, bottom)], fill=AXIS, width=4)
    if right_max is not None:
        right_step = right_step or right_max / 6
        for tick in np.arange(0, right_max + 0.0001, right_step):
            y = bottom - tick / right_max * (bottom - top)
            draw.text((right + 18, y - 14), f"{tick:.1f}%", fill=BLACK, font=FONT_TICK)
        draw.line([(right, top), (right, bottom)], fill=AXIS, width=4)
    return draw


def _x_ticks(
    image: Image.Image,
    labels: list[int],
    plot: tuple[int, int, int, int],
    every: int = 1,
    rotate: bool = True,
) -> None:
    draw = ImageDraw.Draw(image)
    left, _, right, bottom = plot
    step = (right - left) / (len(labels) - 1) if len(labels) > 1 else 0
    for idx, label in enumerate(labels):
        x = int(left + idx * step)
        draw.line([(x, bottom), (x, bottom + 10)], fill=AXIS, width=3)
        if idx % every:
            continue
        if rotate:
            _rotated_text(image, (x - 12, bottom + 5), str(label))
        else:
            draw.text((x - 16, bottom + 10), str(label), fill=BLACK, font=FONT_TICK)


def _legend(
    draw: ImageDraw.ImageDraw,
    items: list[tuple[str, str, str, str]],
    x: int,
    y: int,
    cols: int,
    col_width: int,
) -> None:
    for idx, (label, color, marker, linestyle) in enumerate(items):
        row = idx // cols
        col = idx % cols
        lx = x + col * col_width
        ly = y + row * 46
        if linestyle == "--":
            _draw_dashed_line(draw, (lx, ly + 18), (lx + 64, ly + 18), color, width=5)
        else:
            draw.line([(lx, ly + 18), (lx + 64, ly + 18)], fill=color, width=5)
        _marker(draw, (lx + 32, ly + 18), color, marker, size=12)
        draw.text((lx + 78, ly), label, fill=BLACK, font=FONT_LEGEND)


def _year_metric(table, years, filters: dict[str, object] | None = None, metric: str = "apply_count"):
    subset = table
    if filters:
        for key, value in filters.items():
            subset = subset[subset[key] == value]
    return subset.set_index(COL_APPLY_YEAR)[metric].reindex(years).to_numpy(dtype=float)


def _dual_chart(
    name: str,
    years: list[int],
    left_series: list[tuple[str, np.ndarray, str, str, str]],
    right_series: list[tuple[str, np.ndarray, str, str, str]],
    output_dir: Path,
    left_max: float,
    right_max: float,
    left_step: float,
    right_step: float,
    size: tuple[int, int] = (1900, 1050),
    legend_cols: int = 3,
) -> None:
    image = _new(size)
    draw = ImageDraw.Draw(image)
    plot = (150, 170, size[0] - 170, size[1] - 145)
    _axes(image, plot, left_max, right_max, left_step, right_step)
    _x_ticks(image, years, plot)
    left, top, right, bottom = plot
    draw.text((left, top - 60), "项目数", fill=BLACK, font=FONT_AXIS)
    draw.text((right - 48, top - 60), "资助率", fill=BLACK, font=FONT_AXIS)
    for _, values, color, marker, linestyle in left_series:
        _draw_line_series(draw, _points(values, years, plot, left_max), color, marker, linestyle == "--")
    for _, values, color, marker, linestyle in right_series:
        _draw_line_series(draw, _points(values, years, plot, right_max), color, marker, linestyle == "--")
    items = [(label, color, marker, linestyle) for label, _, color, marker, linestyle in left_series + right_series]
    _legend(draw, items, 340, 34, legend_cols, 430 if legend_cols == 3 else 560)
    _save(image, output_dir, name)


def plot_figure_01(tables: Section2Tables, output_dir: Path) -> None:
    years = tables.yearly[COL_APPLY_YEAR].astype(int).tolist()
    yearly = tables.yearly.set_index(COL_APPLY_YEAR)
    _dual_chart(
        "figure_01_overall",
        years,
        [
            ("申请量", yearly.loc[years, "apply_count"].to_numpy(float), BLACK, "s", "-"),
            ("批准量", yearly.loc[years, "approve_count"].to_numpy(float), BLUE, "s", "-"),
        ],
        [("资助率", yearly.loc[years, "funding_rate_pct"].to_numpy(float), RED, "o", "-")],
        output_dir,
        3000,
        60,
        500,
        10,
    )


def plot_figure_02(tables: Section2Tables, output_dir: Path) -> None:
    years = sorted(tables.discipline_yearly[COL_APPLY_YEAR].unique().astype(int).tolist())
    table = tables.discipline_yearly
    _dual_chart(
        "figure_02_discipline",
        years,
        [
            ("基础数学申请", _year_metric(table, years, {COL_DISCIPLINE: "基础数学"}), BLUE, "s", "-"),
            ("基础数学批准", _year_metric(table, years, {COL_DISCIPLINE: "基础数学"}, "approve_count"), BLUE, "o", "-"),
            ("应用数学申请", _year_metric(table, years, {COL_DISCIPLINE: "应用数学"}), RED, "s", "-"),
            ("应用数学批准", _year_metric(table, years, {COL_DISCIPLINE: "应用数学"}, "approve_count"), RED, "o", "-"),
        ],
        [
            ("基础数学资助率", _year_metric(table, years, {COL_DISCIPLINE: "基础数学"}, "funding_rate_pct"), BLUE, "D", "--"),
            ("应用数学资助率", _year_metric(table, years, {COL_DISCIPLINE: "应用数学"}, "funding_rate_pct"), RED, "D", "--"),
        ],
        output_dir,
        1600,
        60,
        200,
        10,
        size=(2100, 1180),
        legend_cols=2,
    )


def plot_figure_03(tables: Section2Tables, output_dir: Path) -> None:
    years = sorted(tables.gender_yearly[COL_APPLY_YEAR].unique().astype(int).tolist())
    table = tables.gender_yearly
    _dual_chart(
        "figure_03_gender",
        years,
        [
            ("男申请", _year_metric(table, years, {COL_GENDER: "男"}), BLUE, "s", "-"),
            ("男批准", _year_metric(table, years, {COL_GENDER: "男"}, "approve_count"), BLUE, "o", "-"),
            ("女申请", _year_metric(table, years, {COL_GENDER: "女"}), RED, "s", "-"),
            ("女批准", _year_metric(table, years, {COL_GENDER: "女"}, "approve_count"), RED, "o", "-"),
        ],
        [
            ("男资助率", _year_metric(table, years, {COL_GENDER: "男"}, "funding_rate_pct"), BLUE, "D", "--"),
            ("女资助率", _year_metric(table, years, {COL_GENDER: "女"}, "funding_rate_pct"), RED, "D", "--"),
        ],
        output_dir,
        1600,
        80,
        200,
        10,
        size=(2000, 1120),
        legend_cols=2,
    )


def plot_figure_04(tables: Section2Tables, output_dir: Path) -> None:
    years = sorted(tables.is985_yearly[COL_APPLY_YEAR].unique().astype(int).tolist())
    table = tables.is985_yearly
    _dual_chart(
        "figure_04_985",
        years,
        [
            ("985申请", _year_metric(table, years, {COL_IS_985: 1}), BLACK, "^", "--"),
            ("985批准", _year_metric(table, years, {COL_IS_985: 1}, "approve_count"), BLUE, "^", "--"),
            ("非985申请", _year_metric(table, years, {COL_IS_985: 0}), BLACK, "s", "-"),
            ("非985批准", _year_metric(table, years, {COL_IS_985: 0}, "approve_count"), BLUE, "s", "-"),
        ],
        [
            ("985资助率", _year_metric(table, years, {COL_IS_985: 1}, "funding_rate_pct"), RED, "^", "--"),
            ("非985资助率", _year_metric(table, years, {COL_IS_985: 0}, "funding_rate_pct"), RED, "s", "-"),
        ],
        output_dir,
        2500,
        60,
        500,
        10,
        size=(2050, 1120),
        legend_cols=2,
    )


def plot_figure_05(tables: Section2Tables, output_dir: Path) -> None:
    years = sorted(tables.is985_gender_yearly[COL_APPLY_YEAR].unique().astype(int).tolist())
    table = tables.is985_gender_yearly
    groups = [
        ("985男", {COL_IS_985: 1, COL_GENDER: "男"}, BLUE, "^", "--"),
        ("非985男", {COL_IS_985: 0, COL_GENDER: "男"}, BLUE, "s", "-"),
        ("985女", {COL_IS_985: 1, COL_GENDER: "女"}, RED, "^", "--"),
        ("非985女", {COL_IS_985: 0, COL_GENDER: "女"}, RED, "s", "-"),
    ]
    panels = [
        ("申 请 量", "apply_count", 1400, 200, False),
        ("批 准 量", "approve_count", 300, 50, False),
        ("资 助 率", "funding_rate_pct", 100, 10, True),
    ]
    image = _new((2000, 3000))
    draw = ImageDraw.Draw(image)
    for panel_idx, (title, metric, ymax, step, is_pct) in enumerate(panels):
        panel_top = 80 + panel_idx * 950
        plot = (170, panel_top + 150, 1900, panel_top + 770)
        _axes(image, plot, ymax, None, step, left_percent=is_pct)
        _x_ticks(image, years, plot)
        draw.text((940, panel_top + 20), title, fill=BLACK, font=FONT_TITLE)
        draw.text((plot[0], plot[1] - 58), "项目数" if not is_pct else "资助率", fill=BLACK, font=FONT_AXIS)
        for _, filters, color, marker, linestyle in groups:
            _draw_line_series(
                draw,
                _points(_year_metric(table, years, filters, metric), years, plot, ymax),
                color,
                marker,
                linestyle == "--",
            )
        _legend(draw, [(g[0], g[2], g[3], g[4]) for g in groups], 360, panel_top + 64, 2, 420)
    _save(image, output_dir, "figure_05_985_gender_panels")


def plot_figure_06(tables: Section2Tables, output_dir: Path) -> None:
    image = _new((2200, 1200))
    draw = ImageDraw.Draw(image)
    plot = (150, 120, 2000, 980)
    _axes(image, plot, 4500, 60, 500, 10)
    ages = list(range(24, 41))
    age_table = tables.age.set_index(COL_AGE)
    apply_count = age_table.loc[ages, "apply_count"].to_numpy(float)
    approve_count = age_table.loc[ages, "approve_count"].to_numpy(float)
    rate = age_table.loc[ages, "funding_rate_pct"].to_numpy(float)
    left, top, right, bottom = plot
    step = (right - left) / len(ages)
    bar_w = int(step * 0.26)
    for idx, (apply_value, approve_value) in enumerate(zip(apply_count, approve_count, strict=True)):
        center = left + step * idx + step / 2
        y1 = bottom - apply_value / 4500 * (bottom - top)
        y2 = bottom - approve_value / 4500 * (bottom - top)
        draw.rectangle([center - bar_w, y1, center - 3, bottom], fill=GRAY)
        draw.rectangle([center + 3, y2, center + bar_w, bottom], fill=BLUE)
        draw.text((center - 18, bottom + 22), str(ages[idx]), fill=BLACK, font=FONT_TICK)
    line_points = [
        (left + step * idx + step / 2, bottom - value / 60 * (bottom - top))
        for idx, value in enumerate(rate)
    ]
    _draw_line_series(draw, line_points, RED, "o")
    draw.text((left, top - 55), "项目数", fill=BLACK, font=FONT_AXIS)
    draw.text((right - 45, top - 55), "资助率", fill=BLACK, font=FONT_AXIS)
    draw.text((1040, bottom + 58), "年 龄", fill=BLACK, font=FONT_AXIS)
    _legend(draw, [("申请量", GRAY, "s", "-"), ("批准量", BLUE, "s", "-"), ("资助率", RED, "o", "-")], 1620, 150, 1, 300)
    _save(image, output_dir, "figure_06_age_distribution")


def plot_figure_07(tables: Section2Tables, output_dir: Path) -> None:
    image = _new((1750, 1150))
    draw = ImageDraw.Draw(image)
    plot = (150, 100, 1600, 930)
    _axes(image, plot, 70, None, 10, left_percent=True)
    ages = list(range(24, 41))
    age_table = tables.age.set_index(COL_AGE)
    gender_table = tables.age_gender.set_index([COL_AGE, COL_GENDER])
    overall = age_table.reindex(ages)["funding_rate_pct"].to_numpy(float).copy()
    overall[np.array(ages) > 35] = np.nan
    male = np.array(
        [
            gender_table.loc[(age, "男"), "funding_rate_pct"]
            if (age, "男") in gender_table.index and age <= 35
            else np.nan
            for age in ages
        ]
    )
    female = np.array(
        [
            gender_table.loc[(age, "女"), "funding_rate_pct"]
            if (age, "女") in gender_table.index
            else np.nan
            for age in ages
        ]
    )
    for values, color in [(overall, BLACK), (male, BLUE), (female, RED)]:
        _draw_line_series(draw, _points(values, ages, plot, 70), color, "o")
    _x_ticks(image, ages, plot, every=2, rotate=False)
    draw.text((840, plot[3] + 58), "年龄", fill=BLACK, font=FONT_AXIS)
    _legend(draw, [("全体", BLACK, "o", "-"), ("男性", BLUE, "o", "-"), ("女性", RED, "o", "-")], 1280, 120, 1, 300)
    _save(image, output_dir, "figure_07_age_gender_rate")


def plot_figure_08_region_summary(df, output_dir: Path) -> None:
    summary = build_region_summary(df)
    labels = summary[COL_REGION].tolist()
    apply_count = summary["apply_count"].to_numpy(float)
    approve_count = summary["approve_count"].to_numpy(float)
    rate = summary["funding_rate_pct"].to_numpy(float)

    image = _new((1800, 1100))
    draw = ImageDraw.Draw(image)
    plot = (180, 155, 1600, 900)
    _axes(image, plot, 18000, 60, 3000, 10)
    left, top, right, bottom = plot
    draw.text((left, top - 70), "项目数", fill=BLACK, font=FONT_AXIS)
    draw.text((right - 60, top - 70), "资助率", fill=BLACK, font=FONT_AXIS)

    n = len(labels)
    step = (right - left) / n
    bar_w = int(step * 0.22)
    for idx, label in enumerate(labels):
        center = left + step * idx + step / 2
        y_apply = bottom - apply_count[idx] / 18000 * (bottom - top)
        y_approve = bottom - approve_count[idx] / 18000 * (bottom - top)
        draw.rectangle([center - bar_w - 5, y_apply, center - 5, bottom], fill=GRAY)
        draw.rectangle([center + 5, y_approve, center + bar_w + 5, bottom], fill=BLUE)
        tw, _ = _text_size(draw, label, FONT_TICK)
        draw.text((center - tw / 2, bottom + 22), label, fill=BLACK, font=FONT_TICK)

    line_points = [
        (left + step * idx + step / 2, bottom - value / 60 * (bottom - top))
        for idx, value in enumerate(rate)
    ]
    _draw_line_series(draw, line_points, RED, "o")
    _legend(
        draw,
        [("申请量", GRAY, "s", "-"), ("批准量", BLUE, "s", "-"), ("资助率", RED, "o", "-")],
        1060,
        180,
        1,
        300,
    )
    draw.text((470, 45), "按依托单位所在地区统计申请量、批准量和资助率", fill=BLACK, font=FONT_TITLE)
    _save(image, output_dir, "figure_08_region_summary")


def plot_figure_09_province_rate(df, output_dir: Path) -> None:
    summary = build_province_summary(df, min_apply_count=100).copy()
    top = summary.head(10)
    bottom = summary.tail(10).sort_values("funding_rate", ascending=True)
    chart = pd.concat(
        [top.assign(group="资助率较高"), bottom.assign(group="资助率较低")],
        ignore_index=True,
    ).drop_duplicates(subset=[COL_PROVINCE], keep="first")
    chart = chart.sort_values("funding_rate_pct", ascending=True).reset_index(drop=True)

    image = _new((1800, 1350))
    draw = ImageDraw.Draw(image)
    left, top_y, right, bottom_y = 360, 150, 1550, 1160
    max_rate = 60

    draw.text((380, 45), "各省资助率对比（申请量不少于 100 项）", fill=BLACK, font=FONT_TITLE)
    for tick in range(0, max_rate + 1, 10):
        x = left + tick / max_rate * (right - left)
        draw.line([(x, top_y), (x, bottom_y)], fill=GRID, width=2)
        draw.text((x - 34, bottom_y + 20), f"{tick}%", fill=BLACK, font=FONT_TICK)
    draw.line([(left, top_y), (left, bottom_y), (right, bottom_y)], fill=AXIS, width=4)

    n = len(chart)
    row_h = (bottom_y - top_y) / n
    region_colors = {
        "东部地区": "#1f77b4",
        "中部地区": "#2ca02c",
        "西部地区": "#ff7f0e",
        "东北地区": "#9467bd",
        "其他/未划分": "#7f7f7f",
    }
    for idx, row in chart.iterrows():
        y = top_y + idx * row_h + row_h * 0.18
        bar_h = row_h * 0.58
        rate = float(row["funding_rate_pct"])
        x2 = left + rate / max_rate * (right - left)
        color = region_colors.get(str(row[COL_REGION]), "#7f7f7f")
        label = f"{row[COL_PROVINCE]}（{row[COL_REGION]}）"
        draw.text((70, y + 3), label, fill=BLACK, font=FONT_TICK)
        draw.rectangle([left, y, x2, y + bar_h], fill=color)
        draw.text(
            (x2 + 14, y + 2),
            f"{rate:.1f}% / {int(row['apply_count'])}项",
            fill=BLACK,
            font=FONT_TICK,
        )

    legend_items = [
        ("东部", "#1f77b4"),
        ("中部", "#2ca02c"),
        ("西部", "#ff7f0e"),
        ("东北", "#9467bd"),
    ]
    lx = 1120
    ly = 70
    for label, color in legend_items:
        draw.rectangle([lx, ly, lx + 32, ly + 32], fill=color)
        draw.text((lx + 45, ly - 2), label, fill=BLACK, font=FONT_TICK)
        lx += 135
    _save(image, output_dir, "figure_09_province_rate")


def plot_math_figure_08_age_cutoff(
    table: pd.DataFrame,
    output_dir: Path,
    name: str = "math_figure_08_age_cutoff_rate",
) -> None:
    years = sorted(table[COL_APPLY_YEAR].dropna().astype(int).unique().tolist())
    image = _new((1850, 1080))
    draw = ImageDraw.Draw(image)
    plot = (155, 120, 1660, 890)
    _axes(image, plot, 80, None, 10, left_percent=True)
    _x_ticks(image, years, plot)
    styles = [
        ("男性", "男", BLUE, "s"),
        ("女性", "女", RED, "s"),
        ("全体", "全体", BLACK, "s"),
    ]
    for _, gender, color, marker in styles:
        values = (
            table[table[COL_GENDER] == gender]
            .set_index(COL_APPLY_YEAR)
            .reindex(years)["funding_rate_pct"]
            .to_numpy(float)
        )
        _draw_line_series(draw, _points(values, years, plot, 80), color, marker)
    draw.text((plot[0], plot[1] - 58), "资助比例", fill=BLACK, font=FONT_AXIS)
    _legend(draw, [(label, color, marker, "-") for label, _, color, marker in styles], 1070, 690, 1, 300)
    _save(image, output_dir, name)


def plot_math_figure_09_first_nonfirst(
    table: pd.DataFrame,
    output_dir: Path,
    name: str = "math_figure_09_first_nonfirst_rate",
) -> None:
    years = sorted(table[COL_APPLY_YEAR].dropna().astype(int).unique().tolist())
    image = _new((1850, 1080))
    draw = ImageDraw.Draw(image)
    plot = (155, 120, 1660, 890)
    _axes(image, plot, 70, None, 10, left_percent=True)
    _x_ticks(image, years, plot)
    styles = [
        ("首次申请者", "首次申请者", RED, "o"),
        ("非首次申请者", "非首次申请者", BLUE, "s"),
        ("整体申请者", "整体申请者", BLACK, "o"),
    ]
    for _, applicant_type, color, marker in styles:
        values = (
            table[table["applicant_type"] == applicant_type]
            .set_index(COL_APPLY_YEAR)
            .reindex(years)["funding_rate_pct"]
            .to_numpy(float)
        )
        _draw_line_series(draw, _points(values, years, plot, 70), color, marker)
    draw.text((plot[0], plot[1] - 58), "资助率", fill=BLACK, font=FONT_AXIS)
    _legend(draw, [(label, color, marker, "-") for label, _, color, marker in styles], 1050, 150, 1, 380)
    _save(image, output_dir, name)


def plot_stat_figure_01_overall_trend(project_level: pd.DataFrame, output_dir: Path) -> None:
    yearly = (
        project_level.groupby(COL_APPLY_YEAR, sort=True)
        .agg(apply_count=("success", "size"), approve_count=("success", "sum"))
        .reset_index()
    )
    yearly["funding_rate_pct"] = yearly["approve_count"] / yearly["apply_count"] * 100
    years = yearly[COL_APPLY_YEAR].astype(int).tolist()
    indexed = yearly.set_index(COL_APPLY_YEAR)
    _dual_chart(
        "stat_figure_01_overall_trend",
        years,
        [
            ("申请量", indexed.loc[years, "apply_count"].to_numpy(float), BLACK, "s", "-"),
            ("批准量", indexed.loc[years, "approve_count"].to_numpy(float), BLUE, "s", "--"),
        ],
        [("资助率", indexed.loc[years, "funding_rate_pct"].to_numpy(float), RED, "o", ":")],
        output_dir,
        3000,
        60,
        500,
        10,
        size=(2100, 1100),
        legend_cols=3,
    )


def plot_stat_figure_02_application_count_distribution(table: pd.DataFrame, output_dir: Path) -> None:
    image = _new((2200, 920))
    draw = ImageDraw.Draw(image)
    panels = [
        ("申请次数及比例", "applicant_share_pct", 120),
        ("获资助者申请次数及比例", "approved_share_pct", 1180),
    ]
    labels = table["application_count"].astype(int).tolist()
    bar_colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#17becf",
        "#bcbd22",
        "#4c78a8",
        "#f58518",
        "#54a24b",
    ]
    for title, metric, left in panels:
        plot = (left, 150, left + 900, 740)
        _axes(image, plot, 60, None, 10, left_percent=True)
        values = table[metric].to_numpy(float)
        step = (plot[2] - plot[0]) / len(labels)
        bar_w = max(12, int(step * 0.42))
        for idx, value in enumerate(values):
            center = plot[0] + step * idx + step / 2
            y = plot[3] - value / 60 * (plot[3] - plot[1])
            draw.rectangle(
                [center - bar_w / 2, y, center + bar_w / 2, plot[3]],
                fill=bar_colors[idx % len(bar_colors)],
            )
            label = str(labels[idx])
            tw, _ = _text_size(draw, label, FONT_TICK)
            draw.text((center - tw / 2, plot[3] + 18), label, fill=BLACK, font=FONT_TICK)
            if value >= 0.5:
                draw.text((center - 30, y - 34), f"{value:.1f}%", fill=GRAY, font=_font(22))
        draw.text((left + 280, 70), title, fill=BLACK, font=FONT_TITLE)
        draw.text((left + 395, plot[3] + 65), "申请次数", fill=BLACK, font=FONT_AXIS)
        draw.text((plot[0] - 8, plot[1] - 58), "比例", fill=BLACK, font=FONT_AXIS)
    _save(image, output_dir, "stat_figure_02_application_count_distribution")


def plot_stat_figure_04_attempt_success_rate(table: pd.DataFrame, output_dir: Path) -> None:
    years = list(range(2007, 2024))
    image = _new((2050, 1050))
    draw = ImageDraw.Draw(image)
    plot = (150, 120, 1880, 820)
    _axes(image, plot, 45, None, 5, left_percent=True)
    _x_ticks(image, years, plot, every=1, rotate=False)
    palette = [BLACK, "#7f7f7f", "#b0b0b0", BLUE, RED]
    legend_items = []
    for order in range(1, 6):
        subset = table[table[COL_APPLICATION_ORDER] == order].set_index(COL_APPLY_YEAR)
        values = subset.reindex(years)["funding_rate_pct"].to_numpy(float)
        color = palette[order - 1]
        _draw_line_series(draw, _points(values, years, plot, 45), color, "o", dashed=order % 2 == 0)
        legend_items.append((f"第{order}次", color, "o", "--" if order % 2 == 0 else "-"))
    overall_values = (
        table[table["series"] == "当年资助率"]
        .set_index(COL_APPLY_YEAR)
        .reindex(years)["funding_rate_pct"]
        .to_numpy(float)
    )
    _draw_line_series(draw, _points(overall_values, years, plot, 45), "#404040", "D", dashed=True)
    legend_items.append(("当年资助率", "#404040", "D", "--"))
    draw.text((plot[0], plot[1] - 58), "资助率", fill=BLACK, font=FONT_AXIS)
    _legend(draw, legend_items, 360, 45, 6, 260)
    _save(image, output_dir, "stat_figure_04_attempt_success_rate")


def plot_km_survival(
    table: pd.DataFrame,
    output_dir: Path,
    name: str,
    max_groups: int | None = None,
    label_map: dict[str, str] | None = None,
) -> None:
    if table.empty:
        return
    image = _new((1750, 1120))
    draw = ImageDraw.Draw(image)
    plot = (160, 130, 1500, 900)
    _survival_axes(image, plot)
    groups = table["group"].drop_duplicates().tolist()
    if max_groups is not None:
        groups = groups[:max_groups]
    palette = [BLACK, BLUE, RED, "#2ca02c", "#9467bd", "#ff7f0e"]
    legend_items = []
    for idx, group in enumerate(groups):
        subset = table[table["group"] == group].sort_values("duration")
        points = _step_points(
            subset["duration"].astype(float).tolist(),
            subset["survival"].astype(float).tolist(),
            plot,
            x_max=max(1, int(table["duration"].max())),
        )
        color = palette[idx % len(palette)]
        _draw_step_series(draw, points, color, width=5)
        legend_label = label_map.get(str(group), str(group)) if label_map else str(group)
        legend_items.append((legend_label, color, "s", "-"))
    _x_numeric_ticks(image, plot, max(1, int(table["duration"].max())))
    draw.text((plot[0], plot[1] - 60), "生存率", fill=BLACK, font=FONT_AXIS)
    draw.text((760, plot[3] + 70), "申请周期", fill=BLACK, font=FONT_AXIS)
    _legend(draw, legend_items, 1120, 150, 1, 420)
    _save(image, output_dir, name)


def plot_new_old_survival_panels(
    applicant_level: pd.DataFrame,
    project_level: pd.DataFrame,
    years: range,
    output_dir: Path,
    name: str,
) -> None:
    image = _new((2200, 3000))
    draw = ImageDraw.Draw(image)
    years_list = list(years)
    for idx, year in enumerate(years_list):
        row = idx // 2
        col = idx % 2
        panel_left = 180 + col * 1010
        panel_top = 105 + row * 680
        plot = (panel_left, panel_top + 120, panel_left + 760, panel_top + 535)
        _small_survival_axes(image, plot)
        curves = _new_old_curves_for_year(applicant_level, project_level, year)
        x_max = max(
            1,
            int(max([curve["duration"].max() for curve in curves.values() if not curve.empty] or [1])),
        )
        colors = {"老人": RED, "新人": "#00bfc4"}
        for group, curve in curves.items():
            points = _step_points(
                curve["duration"].astype(float).tolist(),
                curve["survival"].astype(float).tolist(),
                plot,
                x_max=x_max,
            )
            _draw_step_series(draw, points, colors[group], width=4)
        _small_x_numeric_ticks(image, plot, x_max)
        draw.text((panel_left + 335, panel_top + 20), f"{year}年", fill=BLACK, font=FONT_TITLE)
        draw.text((plot[0], plot[1] - 38), "生存率", fill=BLACK, font=_font(24))
        draw.text((plot[0] + 305, plot[3] + 42), "申请周期", fill=BLACK, font=_font(24))
        _legend(
            draw,
            [("老人", RED, "s", "-"), ("新人", "#00bfc4", "s", "-")],
            plot[2] - 155,
            plot[1] + 25,
            1,
            160,
        )
    _save(image, output_dir, name)


def _new_old_curves_for_year(
    applicant_level: pd.DataFrame,
    project_level: pd.DataFrame,
    year: int,
) -> dict[str, pd.DataFrame]:
    active = (
        project_level.loc[project_level[COL_APPLY_YEAR] == year, [COL_APPLICANT_ID, COL_APPLICATION_ORDER]]
        .sort_values([COL_APPLICANT_ID, COL_APPLICATION_ORDER], kind="mergesort")
        .drop_duplicates(COL_APPLICANT_ID, keep="first")
        .rename(columns={COL_APPLICATION_ORDER: "order_at_year"})
    )
    cohort = active.merge(applicant_level, on=COL_APPLICANT_ID, how="left", validate="one_to_one")
    cohort["year_group"] = np.where(cohort["order_at_year"] == 1, "新人", "老人")
    approved_order = pd.to_numeric(cohort[COL_APPROVED_ORDER], errors="coerce")
    order_at_year = cohort["order_at_year"].astype(int)
    total_count = cohort[COL_APPLICATION_COUNT].astype(int)
    cohort[COL_EVENT] = ((approved_order.notna()) & (approved_order >= order_at_year)).astype(int)
    cohort[COL_DURATION] = np.where(
        cohort[COL_EVENT] == 1,
        approved_order - order_at_year + 1,
        total_count - order_at_year + 1,
    ).astype(int)
    return {
        group: kaplan_meier(subset)
        for group, subset in cohort.groupby("year_group", sort=True)
        if group in {"新人", "老人"}
    }


def _step_points(
    x_values: list[float],
    y_values: list[float],
    plot: tuple[int, int, int, int],
    x_max: int,
) -> list[tuple[float, float]]:
    left, top, right, bottom = plot
    points: list[tuple[float, float]] = []
    prev_x = x_values[0]
    prev_y = y_values[0]
    for x, y in zip(x_values[1:], y_values[1:], strict=True):
        x_prev_px = left + prev_x / x_max * (right - left)
        x_px = left + x / x_max * (right - left)
        y_prev_px = bottom - prev_y * (bottom - top)
        y_px = bottom - y * (bottom - top)
        points.append((x_prev_px, y_prev_px))
        points.append((x_px, y_prev_px))
        points.append((x_px, y_px))
        prev_x, prev_y = x, y
    return points


def _draw_step_series(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: str,
    width: int = 4,
) -> None:
    if len(points) < 2:
        return
    for first, second in zip(points, points[1:], strict=False):
        draw.line([first, second], fill=color, width=width)
    for point in points[::3]:
        _marker(draw, point, color, "s", size=8)


def _x_numeric_ticks(image: Image.Image, plot: tuple[int, int, int, int], x_max: int) -> None:
    draw = ImageDraw.Draw(image)
    left, _, right, bottom = plot
    for tick in range(0, x_max + 1):
        x = left + tick / x_max * (right - left)
        draw.line([(x, bottom), (x, bottom + 10)], fill=AXIS, width=3)
        if tick % max(1, math.ceil(x_max / 10)) == 0:
            draw.text((x - 10, bottom + 18), str(tick), fill=BLACK, font=FONT_TICK)


def _survival_axes(image: Image.Image, plot: tuple[int, int, int, int]) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = plot
    for tick in [0, 0.25, 0.50, 0.75, 1.00]:
        y = bottom - tick * (bottom - top)
        draw.line([(left, y), (right, y)], fill=GRID, width=3)
        label = f"{tick:.2f}"
        tw, th = _text_size(draw, label, FONT_TICK)
        draw.text((left - tw - 18, y - th / 2), label, fill=BLACK, font=FONT_TICK)
    draw.line([(left, top), (left, bottom), (right, bottom)], fill=AXIS, width=4)


def _small_survival_axes(image: Image.Image, plot: tuple[int, int, int, int]) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = plot
    font = _font(22)
    for tick in [0, 0.25, 0.50, 0.75, 1.00]:
        y = bottom - tick * (bottom - top)
        draw.line([(left, y), (right, y)], fill=GRID, width=2)
        label = f"{tick:.2f}"
        tw, th = _text_size(draw, label, font)
        draw.text((left - tw - 12, y - th / 2), label, fill=BLACK, font=font)
    draw.line([(left, top), (left, bottom), (right, bottom)], fill=AXIS, width=3)


def _small_x_numeric_ticks(image: Image.Image, plot: tuple[int, int, int, int], x_max: int) -> None:
    draw = ImageDraw.Draw(image)
    left, _, right, bottom = plot
    font = _font(20)
    for tick in range(0, x_max + 1):
        x = left + tick / x_max * (right - left)
        draw.line([(x, bottom), (x, bottom + 7)], fill=AXIS, width=2)
        if tick % max(1, math.ceil(x_max / 8)) == 0:
            draw.text((x - 8, bottom + 11), str(tick), fill=BLACK, font=font)
