# 国家自然科学基金青年项目：第 2 节图表复现与申请人维度分析

## 文件结构

```text
nsfc/
├─ README.md
├─ requirements.txt
├─ configs/
│  └─ reproduction.yml
├─ data/
│  ├─ raw/
│  │  └─ 青年1998-2023raw.xlsx
│  └─ processed/
│     ├─ project_level_clean.csv
│     ├─ project_level_with_applicants.csv
│     ├─ applicant_level_clean.csv
│     ├─ applicant_application_count_distribution.csv
│     ├─ first_nonfirst_yearly.csv
│     ├─ attempt_success_rate_yearly.csv
│     ├─ age_cutoff_funding_rate.csv
│     ├─ region_summary.csv
│     ├─ province_summary_min100.csv
│     ├─ survival_km_*.csv
│     ├─ survival_summary_by_group.csv
│     ├─ paper_table_0*.csv
│     ├─ gw_test_results.csv
│     ├─ applicant_tables.xlsx
│     └─ survival_tables.xlsx
├─ code/
│  ├─ generate_figures.py
│  └─ nsfc_youth/
│     ├─ data.py
│     ├─ applicant.py
│     ├─ survival.py
│     ├─ large_plotting.py
│     ├─ reference.py
│     └─ similarity.py
└─ figures/
   ├─ figure_01_overall.png
   ├─ ...
   └─ stat_figure_07_new_old_survival_2013_2020.png
```

## 运行方法

在本机进入这个文件夹后运行：

```powershell
cd D:\桌面\data_science\nsfc
python -m pip install -r requirements.txt
python .\code\generate_figures.py
```

脚本会重新读取 `data/raw/青年1998-2023raw.xlsx`，覆盖生成 `data/processed/` 和 `figures/` 里的文件。

## 数据口径

原始 Excel 中每一行代表一条青年科学基金项目申请记录，因此项目维度统计仍采用“项目维度”口径，最终保留 29,838 条项目记录，其中获批 8,673 条，总资助率约 29.1%。

主要处理步骤在 `code/nsfc_youth/data.py` 中：

- 去掉字段名和文本字段前后的空格。
- 将申请年、年龄、`is_985`、`success` 等字段转成数值。
- 使用原始 Excel 中的 `is_985` 字段，不重新整理 985 高校名单。
- 按申请代码划分学科：`A01-A03` 记为基础数学，`A04-A06` 记为应用数学。
- 按年份、学科、性别、985、年龄、省份和地区汇总申请量、批准量、资助率。

核心计算公式：

```text
申请量 = 分组内记录条数
批准量 = 分组内 success = 1 的记录条数
资助率 = 批准量 / 申请量
```

## 申请人维度与申请周期

新增申请人维度处理在 `code/nsfc_youth/applicant.py` 和 `code/nsfc_youth/survival.py` 中：

- 申请人唯一标识采用论文口径：`申请人姓名 + 出生日期`。
- 聚合后共有 15,173 名申请人，其中最终获批 8,673 人。
- 每条项目记录补充 `applicant_id`、`application_order`、是否首次申请、是否非首次申请。
- 获批者的申请周期为“获批所在申请次序”；未获批者作为右删失数据，申请周期为“已观测申请次数”，表格中记为 `k+`。
- 职称、学位等缺失值不删除整行，保留为缺失或 `未填/缺失`。

当前 Excel 的 `资助类别` 全部为“青年科学基金项目”，因此本项目不纳入任何“青年获批后进一步获批面上项目”的图表或统计。

## 图片说明

项目维度图片：

- `figure_01_overall.png`：1998-2023 年总体申请量、批准量和资助率。
- `figure_02_discipline.png`：基础数学和应用数学的年度变化。
- `figure_03_gender.png`：男性、女性申请量和资助率。
- `figure_04_985.png`：985 单位与非 985 单位申请情况。
- `figure_05_985_gender_panels.png`：985/非 985 与性别交叉后的年度变化。
- `figure_06_age_distribution.png`：不同年龄的申请量、批准量和资助率。
- `figure_07_age_gender_rate.png`：不同年龄下男性、女性资助率对比。
- `figure_08_region_summary.png`：按依托单位所在省份划分东部、中部、西部、东北，比较不同地区申请量、批准量和资助率。
- `figure_09_province_rate.png`：按省份比较资助率，只展示申请量不少于 100 的省份，避免样本太少导致排序失真。

申请人维度与申请周期图片：

- `math_figure_08_age_cutoff_rate.png`：按申请年龄截止前年获得资助比例。
- `math_figure_09_first_nonfirst_rate.png`：首次、非首次与整体申请者资助率对比。
- `stat_figure_01_overall_trend.png`：申请量、批准量和资助率总体变化。
- `stat_figure_02_application_count_distribution.png`：申请次数分布与获资助者申请次数分布。
- `stat_figure_03_first_nonfirst_rate.png`：首次、非首次与整体申请者资助率对比。
- `stat_figure_04_attempt_success_rate.png`：不同申请次序的资助率变化。
- `stat_figure_05_period_survival.png`：不同时期申请者的 K-M 生存曲线。
- `stat_figure_06_new_old_survival_2005_2012.png`：2005-2012 年新人、老人申请周期生存曲线。
- `stat_figure_07_new_old_survival_2013_2020.png`：2013-2020 年新人、老人申请周期生存曲线。
- `innovation_km_gender.png`：按性别分组的 K-M 生存曲线。
- `innovation_km_985.png`：按 985/非 985 分组的 K-M 生存曲线。
- `innovation_km_region.png`：按地区分组的 K-M 生存曲线。

## 表格说明与必须使用的数据

`data/processed/` 下的 CSV 是正式分析和复现用的主表；`applicant_tables.xlsx` 和 `survival_tables.xlsx` 只是把同一批 CSV 汇总成 Excel 工作簿，便于人工查看，后续正文、制图和校验应优先使用 CSV。

必须使用的项目表格：

- `project_level_clean.csv`：清洗后的项目级核心表，是第 2 节项目维度图片的基础数据，也用于核验 29,838 条申请记录、8,673 条获批记录和总体资助率。
- `project_level_with_applicants.csv`：在项目级记录上补充 `applicant_id`、`application_order`、`is_first_application`、`is_repeat_application`，是首次/非首次资助率、不同申请次序资助率、新人/老人申请周期曲线必须使用的底表。
- `region_summary.csv`：地区层面的申请量、批准量和资助率汇总，用于地区比较图和地区描述性统计。
- `province_summary_min100.csv`：省份层面的申请量、批准量和资助率汇总，只保留申请量不少于 100 的省份，用于省份资助率排序图。

必须使用的申请人维度表格：

- `applicant_level_clean.csv`：每位申请人一行，是申请人维度分析和申请周期生存分析的核心表。关键字段包括 `application_count`、`approved_application_order`、`event`、`duration`、`censored`、`first_apply_year`、`first_is_985`、`first_region`。
- `applicant_application_count_distribution.csv`：申请次数分布表，包含全体申请人和最终获资助者的申请次数占比，用于 `stat_figure_02_application_count_distribution.png`，也是申请次数分布表必须使用的数据。
- `first_nonfirst_yearly.csv`：逐年首次申请者、非首次申请者和整体申请者的申请量、批准量、资助率，用于 `math_figure_09_first_nonfirst_rate.png` 和 `stat_figure_03_first_nonfirst_rate.png`。
- `attempt_success_rate_yearly.csv`：2007-2023 年第 1-5 次申请及当年总体资助率表，用于 `stat_figure_04_attempt_success_rate.png`。其中“第几次”来自 `application_order`，即按 `申请人姓名 + 出生日期` 聚合后每位申请人在样本内的申请次序。
- `age_cutoff_funding_rate.csv`：按申请年龄截止年前的获资助比例统计，用于 `math_figure_08_age_cutoff_rate.png`。

必须使用的申请周期和假设检验表格：

- `survival_km_overall.csv`：全体申请人的 K-M 估计结果，包含 `duration`、在险人数、事件数、删失数、生存率和累计获批概率。
- `survival_km_by_period.csv`：按首次申请时间段 `1998-2002 / 2003-2007 / 2008-2012 / 2013-2017` 分组的 K-M 曲线，用于 `stat_figure_05_period_survival.png`。
- `survival_km_by_gender.csv`、`survival_km_by_985.csv`、`survival_km_by_region.csv`：分别用于性别、985/非 985、地区分组的创新 K-M 曲线。
- `survival_summary_by_group.csv`：各分组的申请人数、获批人数、删失人数、事件率、K-M 均值和分位数，是撰写分组申请周期结论必须使用的汇总表。
- `paper_table_03_first_year_distribution.csv`：按首次申请年份统计申请周期 `k/k+` 分布，其中 `k` 表示第 k 次申请获批，`k+` 表示观测到第 k 次仍未获批的右删失。
- `paper_table_04_first_year_km.csv`：按首次申请年份计算 K-M 平均申请周期和分位数。
- `paper_table_05_overall_year_distribution.csv`：按年度申请人总体口径统计申请周期 `k/k+` 分布。
- `paper_table_06_overall_year_km.csv`：按年度申请人总体口径计算 K-M 平均申请周期和分位数。
- `paper_table_07_all_applicants_km.csv`：全样本申请周期 K-M 均值和分位数汇总。
- `gw_test_results.csv`：G-W/M-H 假设检验结果表，包含时间段、性别、985/非 985、地区以及逐年新人/老人对比的检验统计量、自由度和 p 值；复现论文假设检验表和新增创新分析时必须使用。

## 中间数据

`data/processed/project_level_clean.csv` 是清洗后的项目级数据，便于检查每条记录如何进入统计。

`data/processed/project_level_with_applicants.csv` 是补充申请人编号和申请次序后的项目级数据，供首次/非首次申请、不同申请次序资助率、新人/老人对比使用。

`data/processed/applicant_level_clean.csv` 是申请人级数据，每位申请人一行，包含首次申请年、申请次数、申请周期、是否获批、性别、985、省份和地区等字段。

`data/processed/applicant_application_count_distribution.csv` 对应申请次数分布统计。

`data/processed/first_nonfirst_yearly.csv` 对应首次、非首次与整体申请者逐年资助率。

`data/processed/attempt_success_rate_yearly.csv` 对应第 1-5 次申请及当年总体资助率逐年统计。

`data/processed/survival_km_*.csv` 保存总体和分组 K-M 生存曲线。

`data/processed/survival_summary_by_group.csv` 保存各分组申请周期的 K-M 均值、分位数、事件数和删失数。

`data/processed/paper_table_0*.csv` 保存用于复现《数理统计与管理》申请周期表格的年度分布表、K-M 均值表和全样本分位数表。

`data/processed/gw_test_results.csv` 保存时间段、性别、985、地区及逐年新人/老人对比的 G-W/M-H 检验结果。

`data/processed/region_summary.csv` 和 `data/processed/province_summary_min100.csv` 分别保存地区和省份汇总统计。

地区划分使用以下口径：

- 东部地区：北京、天津、河北、上海、江苏、浙江、福建、山东、广东、海南。
- 中部地区：山西、安徽、江西、河南、湖北、湖南。
- 西部地区：内蒙古、广西、重庆、四川、贵州、云南、西藏、陕西、甘肃、青海、宁夏、新疆。
- 东北地区：辽宁、吉林、黑龙江。

原始数据中少量港澳记录不在上述四类中，代码单独放在 `其他/未划分`，不强行并入任何地区。

## 代码文件

`code/generate_figures.py` 是入口脚本，负责串起数据读取、校验、中间表输出和绘图。

`code/nsfc_youth/data.py` 负责项目维度数据清洗、字段标准化、分组统计和基础校验。

`code/nsfc_youth/applicant.py` 负责申请人维度聚合、申请次序计算和申请人表输出。

`code/nsfc_youth/survival.py` 负责 K-M 估计、申请周期均值/分位数和 G-W/M-H 检验。

`code/nsfc_youth/large_plotting.py` 负责出图。图形尽量贴近论文里的 Excel 风格。

## 说明

本文件夹在原先第 2 节项目维度复现基础上，继续增加申请人维度描述性统计、项目申请周期 K-M 估计和假设检验。
