# 中国商品期货会员持仓研究

四套截面策略为**粘性净多**、**持久粘性身份**、**持久身份 + 持仓流否决**、**粘性净多 + 基差动量 + 负偏度**，见 [主研究报告](docs/research.md)。正式时序策略为**持久身份分位 + 粘性广度确认**（`ts_id_breadth_active_10d`），时序 IC、未来收益诊断与该策略账户结果见报告第五节。

分层保持清晰：`research/` 只计算因子和统计；`strategies/` 形成目标权重；`backtest/` 负责账户、整数手、非交割执行、历史费用和绩效。三层共用 `src/` 的日面板、时点流动性池和分区守卫。

## 常用入口

回测使用 pandas 3.0 或更新版本读取现有交易参数 pickle。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m research.member.review --jobs 8
PYTHONDONTWRITEBYTECODE=1 python -m backtest.engine --start 2011 --end 2021 --jobs 8
PYTHONDONTWRITEBYTECODE=1 python -m backtest.engine persist_identity --research --jobs 8
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider
```

说明：

- `research.member.review`：在 2011–2021（2010 预热）检验会员分组、持仓流增量与末位比例插补敏感性，输出至 `runs/research/member_review/`。
- `research.member.timeseries --jobs 8`：一次加载输入，依次运行三组预声明时序研究：核心时序 IC 与原值/分位对照、持仓流加速与方向广度（`flow_experiment/`）、身份分位的广度确认与五档未来收益（`economic_bridge/`）。`--study core|flow|breadth` 只跑其中一组。结果在 `runs/research/member_timeseries/`。
- `research.member.extensions`：展示保留的粘性身份、持仓流及 5 日平滑因子。当前 CSV 与图仅包含保留因子，当前完整检验族直接保存为对应研究目录下的 `full_*.csv`，校正值不因展示筛选而重算。旧实验与旧版本备份删除，不另建归档目录。
- `backtest.engine --research` / `--oos` / `--start 2011 --end 2025`：用统一的非交割执行与历史手续费重跑现役策略及等权基准。每个策略单独存放于 `runs/strategies/<策略>/{research,oos,2011-2025}/`，基准在 `runs/strategies/benchmark/`，某类别的策略全部在运行范围内时另写该类别的对比（截面在 `runs/strategies/comparison/`，时序在 `comparison_ts/`）。省略 `--family` 时运行全部类别。
- `backtest.engine persist_identity --research`：运行持久粘性身份策略，只要求自身信号有效。结果保存在 `runs/strategies/persist_identity/`。
- `backtest.engine persist_identity_flow_veto --research`：持久粘性身份的同一候选与两端选样，5 日持仓流只否决开仓。保持原身份前后10%、流量百分位≤20%/≥80%的否决规则；否决后不补人，剩余重新等权。2026-12-02 按用户条件完成一次对称人数版 OOS 比较后，因其净年化较低而恢复原版；两版比较仅作事后选择记录。
- `backtest.engine sticky_basis_skew --research`：运行粘性净多、基差动量与负偏度的等权排名组合。持有天数只在 `strategies/member_price/sticky_basis_skew.py` 顶部的 `HOLDING_DAYS` 修改，默认 10 日；非默认持有期结果写入 `holding_<天数>/`。该策略不进入对比图或报告绩效表。
- `backtest.engine --family member_ts --start 2011 --end 2025`：运行正式时序策略 `ts_id_breadth_active_10d` 的研究期、样本外与连续账户，对比图写入 `runs/strategies/comparison_ts/`。
- `backtest.engine --start 2016 --end 2021`：旧研究期入口，结果写入各策略的 `legacy_research/`。

刷新历史执行参数或合约规格时限定研究分区日期：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m download.getExecutionParameters --partition research --start-date 20100104 --end-date 20211231
PYTHONDONTWRITEBYTECODE=1 python -m download.getContractSpecifications --start-date 20100104 --end-date 20211231
```

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `src/config.py`、`src/data.py` | 品种范围、分区守卫、日面板与流动性资格 |
| `src/costs.py` | 历史手续费、保证金、容量与跌停约束 |
| `research/factors/member.py` | 研报指标、粘性净多及会员画像与流因子 |
| `research/factors/price.py` | 基差动量与负向偏度 |
| `research/ic/` | IC、收益标签、HAC 与 BH |
| `research/member/` | 2011–2021 会员研究入口 |
| `strategies/member/` | 纯会员截面策略 |
| `strategies/member_price/` | `sticky_basis_skew`、`identity_basis_skew` |
| `backtest/engine.py` | 整数手非交割回测与策略对比总入口 |
| `docs/research.md` | 唯一活跃研究报告 |
| `tests/` | 合成数据单元测试 |

生成结果按用途存放：

| 目录 | 内容 |
| --- | --- |
| `runs/research/panel/` | 研究期日面板、输入签名与年度品种池 |
| `runs/research/member_review/`、`member_extensions/`、`member_timeseries/` | 当前会员因子及 IC 研究。完整检验表与展示视图存放在各研究的结果目录，需要区分时，完整表使用 `full_` 前缀 |
| `runs/strategies/<策略>/`、`runs/strategies/benchmark/` | 独立账户的逐日账本、成交、统计与图。`research/`、`oos/`、`2011-2025/` 分别对应研究期、独立样本外和连续账户 |
| `runs/strategies/comparison/` | 三套纯会员截面策略与基准的分区对比 |
| `runs/strategies/comparison_ts/` | 正式时序策略与基准的分区对比，`oos/primary_test.csv` 为预声明主检验 |
| `runs/research/member_timeseries/economic_bridge/` | 共同样本 IC、五档诊断与完整预声明研究记录 |

## 数据与规范

- `data/research/` 存放 2010-01-04–2021-12-31；`data/oos/` 存放 2022–2025，仅限显式授权且事先声明协议的评价，已读过的结果不能用于反调规格。
- 凭证只由鉴权函数读取，不输出、不提交；不改写原始行情与排名记录；不添加未经批准的新依赖。
- 本地 `data/`、`runs/` 已通过 `.gitignore` 忽略，克隆后可通过上述入口重新生成。
- 逐合约行情和执行参数直接从分区源文件读取，合并表在当前 Python 进程内复用。

## CTA 报告的动量研究与画图

第 4.4、4.5 节和 CTA 敏感性图的可运行入口：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m backtest.cta_diagnostics --check-sensitivity
PYTHONDONTWRITEBYTECODE=1 python -m research.member.momentum
PYTHONDONTWRITEBYTECODE=1 python -m research.member.cta_plots
```

有父级 `backtest_cta_pack` 时，第一步校验原账本、导出冻结信号和实际开盘收益，重建固定动量组合，并对照原参数实验。没有外部框架时，使用本仓库 `runs/strategies/cta_member/` 的 `research_inputs.npz`、`account_weights.npz` 和逐日 CSV 检查点重放；因此迁移时需同时保留这些输入，单独克隆代码不包含外部数据。

研究层不构造仓位。`research.member.momentum` 计算信号相关、收益回归和共同样本残差 IC；`--plot-only` 可只重画。完整检验记录为 `full_momentum_*.csv`，结果均是对已读样本的探索性复核。

参数实验的原始目标权重没有随单位结果提供。脚本保留原逐日结果作为检查点，重算汇总、费用压力和全部报告图；重建规则的差异写入 `sensitivity_reproduction_check.csv`，不把它冒充原程序的完全恢复。动量控制组合与原拷入汇总的差异在 `momentum_reproduction_check.csv`。现役策略规则未改变。
