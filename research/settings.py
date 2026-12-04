"""定义会员因子检验的日期、收益期限和最小样本。"""
from __future__ import annotations

# 2026-11-25 扩展会员研究已确认；完整定义及检验族由统一研究入口冻结。
MEMBER_REVIEW = {
    "start": "2011-01-04",
    "end": "2021-12-31",
    "horizons": (1, 5, 10, 20),
    "min_names": 8,
    "min_days": 120,
}
