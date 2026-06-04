from __future__ import annotations

from pathlib import Path

from nsfc_youth.applicant import (
    build_applicant_tables,
    save_applicant_outputs,
    validate_applicant_tables,
)
from nsfc_youth.data import (
    build_section2_tables,
    load_project_data,
    save_processed_outputs,
    validate_section2,
)
from nsfc_youth.large_plotting import render_applicant_python_figures, render_large_python_figures
from nsfc_youth.reference import load_reproduction_config, render_reference_crops
from nsfc_youth.similarity import compare_published_crops, save_similarity_report
from nsfc_youth.survival import build_survival_outputs, save_survival_outputs


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "raw" / "青年1998-2023raw.xlsx"
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "figures"
    config_path = project_root / "configs" / "reproduction.yml"

    df = load_project_data(data_path)
    tables = build_section2_tables(df)
    validate_section2(df, tables)

    applicant_tables = build_applicant_tables(df)
    validate_applicant_tables(applicant_tables)
    survival_outputs = build_survival_outputs(
        applicant_tables.applicant_level,
        applicant_tables.project_level,
    )

    save_processed_outputs(applicant_tables.project_level, processed_dir)
    save_applicant_outputs(applicant_tables, processed_dir)
    save_survival_outputs(survival_outputs, processed_dir)

    _clean_png_outputs(figures_dir)
    render_large_python_figures(tables, figures_dir, df=applicant_tables.project_level)
    render_applicant_python_figures(applicant_tables, survival_outputs, figures_dir)

    config = load_reproduction_config(config_path, project_root=project_root)
    render_reference_crops(config)
    similarity_results = compare_published_crops(config)
    report_path = save_similarity_report(similarity_results, config.work_dir)

    print("数据校验通过：")
    print(f"- 项目申请记录数：{len(df):,}")
    print(f"- 获批记录数：{int(df['success'].sum()):,}")
    print(f"- 申请人数：{len(applicant_tables.applicant_level):,}")
    print(f"- 获批申请人数：{int(applicant_tables.applicant_level['event'].sum()):,}")
    print(f"- 总资助率：{df['success'].mean() * 100:.1f}%")
    print(f"处理后数据已保存到：{processed_dir}")
    print(f"Python 高清图片已生成到：{figures_dir}")
    print(f"参考裁剪和比对报告已保存到：{report_path.parent}")


def _clean_png_outputs(figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for path in figures_dir.glob("*.png"):
        path.unlink()


if __name__ == "__main__":
    main()
