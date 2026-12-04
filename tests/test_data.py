"""数据分区、流动性和历史合约的合成数据测试。"""

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import data as D


def test_pickle_directory_cache_reuses_memory_without_writing_runs(tmp_path, monkeypatch):
    data = tmp_path / "data"
    source = data / "research" / "contracts"
    source.mkdir(parents=True)
    runs = tmp_path / "runs"
    monkeypatch.setattr(C, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(C, "DATA_ROOT", data)
    monkeypatch.setattr(C, "RUNS_DIR", runs)

    first = source / "A.pkl"
    pd.DataFrame({"value": [1]}).to_pickle(first)
    reads = []

    def build(entries):
        reads.append([entry.name for entry in entries])
        return pd.concat([pd.read_pickle(entry.path) for entry in entries], ignore_index=True)

    original = C.cached_pickle_directory(source, "research", build_fn=build)
    repeated = C.cached_pickle_directory(source, "research", build_fn=build)
    assert repeated is original
    pd.DataFrame({"value": [2]}).to_pickle(source / "B.pkl")
    refreshed = C.cached_pickle_directory(source, "research", build_fn=build)
    assert refreshed.value.tolist() == [1, 2]
    assert reads == [["A.pkl"], ["A.pkl", "B.pkl"]]
    assert not runs.exists()


def test_partition_guards_seal_paths_and_dates():
    assert C.daily_dir("research") == C.DATA_ROOT / "research" / "daily"
    assert C.minute_dir("oos") == C.DATA_ROOT / "oos" / "minute"
    assert C.RESEARCH_FEE_PATH == C.DATA_ROOT / "research" / "execution" / "fee_history.csv"
    first, last = pd.Timestamp("2021-12-31").date(), pd.Timestamp("2022-01-04").date()
    assert C.split_period(first, last) == [("research", first, C.RESEARCH_END), ("oos", C.OOS_START, last)]
    C.assert_research_only(C.daily_dir("research") / "contracts" / "CU2101.pkl")
    C.assert_no_holdout_dates(pd.to_datetime(["2021-12-31"]))
    with pytest.raises(C.HoldoutViolation):
        C.assert_research_only(C.daily_dir("oos") / "contracts" / "CU2201.pkl")
    with pytest.raises(C.HoldoutViolation):
        C.assert_research_only(C.minute_dir("oos") / "CU.parquet")
    with pytest.raises(C.HoldoutViolation):
        C.assert_research_only(C.DATA_ROOT / "oos" / "future_dataset" / "A.parquet")
    with pytest.raises(C.HoldoutViolation):
        C.assert_research_only(C.ARCHIVE_DIR / "minute" / "A.parquet")
    with pytest.raises(C.HoldoutViolation):
        C.assert_no_holdout_dates(pd.to_datetime(["2022-01-04"]))


def test_minute_merge_uses_trading_dates_and_preserves_legacy_columns(tmp_path):
    from download.getMinutes import _missing_edges, write_shard

    path = tmp_path / "A.parquet"
    index = pd.DatetimeIndex(["2021-12-30 21:00"], name="datetime")
    old = pd.DataFrame({"trading_date": pd.to_datetime(["2021-12-31"]), "close": [100],
                        "legacy": [2]}, index=index)
    old.to_parquet(path)
    new = pd.DataFrame({"trading_date": pd.to_datetime(["2021-12-31"]), "close": [101],
                        "high": [102]}, index=index)
    write_shard(path, "research", new)
    result = pd.read_parquet(path)
    assert result.loc[index[0], ["close", "high", "legacy"]].tolist() == [101, 102, 2]
    days = pd.DatetimeIndex(["2021-12-30", "2021-12-31"])
    assert _missing_edges(path, "research", days) == [(days[0].date(), days[0].date())]
    assert _missing_edges(path, "research", days[1:]) == []
    lock = path.with_suffix(".parquet.lock")
    lock.touch()
    with pytest.raises(FileExistsError):
        write_shard(path, "research", new)
    lock.unlink()
    cross = new.set_axis(pd.DatetimeIndex(["2021-12-31 21:00"], name="datetime")).assign(
        trading_date=pd.Timestamp("2022-01-04")
    )
    with pytest.raises(C.HoldoutViolation):
        write_shard(path, "research", cross)
    pd.testing.assert_frame_equal(pd.read_parquet(path), result)
    oos_path = tmp_path / "oos" / "A.parquet"
    write_shard(oos_path, "oos", cross)
    assert pd.read_parquet(oos_path).loc[cross.index[0], "trading_date"] == pd.Timestamp("2022-01-04")


def test_partial_fee_refresh_keeps_dates_the_vendor_did_not_return(tmp_path):
    from download.getFeeHistory import update_history

    path = tmp_path / "fee_history.csv"
    dates = pd.to_datetime(["2021-12-29", "2021-12-30", "2021-12-31"])
    existing = pd.DataFrame({"symbol": ["A", "A", "B"], "trading_date": dates, "open_commission": [1., 2., 3.]})
    existing.to_csv(path, index=False)
    incoming = existing.iloc[[1]].assign(open_commission=4.)

    update_history(path, "research", incoming)

    expected = existing.copy()
    expected.loc[1, "open_commission"] = 4.
    pd.testing.assert_frame_equal(pd.read_csv(path, parse_dates=["trading_date"]), expected)


def synthetic_panel(n_days: int = 400, symbols=("AA", "BB", "CC", "DD"), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n_days)
    rows = []
    for k, symbol in enumerate(symbols):
        ret = rng.normal(0.0002 * k, 0.012, n_days)
        rows.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "sector": "x",
            "ret1": ret, "turnover_total": 1e9, "c1_volume": 1000.0,
            "c1_contract": f"{symbol}0001", "c1_prev_close": 100.0,
        }))
    panel = pd.concat(rows, ignore_index=True)
    panel.loc[panel.groupby("symbol").head(1).index, "ret1"] = np.nan
    return panel


def test_eligibility_requires_full_window_and_ignores_future_turnover():
    panel = synthetic_panel()
    before = D.eligibility(panel)
    changed = panel.copy()
    cut = panel["date"].iloc[250]
    changed.loc[changed["date"] > cut, "turnover_total"] = 0.0
    after = D.eligibility(changed)
    past = panel["date"] <= cut
    pd.testing.assert_series_equal(before[past], after[past])
    assert before[past].iloc[-1]

    dates = pd.bdate_range("2020-01-01", periods=242)
    panel = pd.DataFrame({
        "date": dates,
        "symbol": ["A"] * len(dates),
        "turnover_total": [500_000_000.0] * len(dates),
        "c1_volume": [1.0] * len(dates),
        "ret1": [0.01] * len(dates),
    })

    eligible = D.eligibility(panel)

    assert eligible.iloc[:-1].eq(False).all()
    assert eligible.iloc[-1]


def test_to_single_sided_halves_only_before_2020():
    from src import data as D

    frame = pd.DataFrame({
        "date": pd.to_datetime(["2019-12-31", "2020-01-02"]),
        "close": [100.0, 100.0], "volume": [200, 100], "total_turnover": [4e6, 2e6],
        "open_interest": [1000, 500],
    })
    out = D.to_single_sided(frame)
    assert out["volume"].tolist() == [100.0, 100.0]
    assert out["open_interest"].tolist() == [500.0, 500.0]
    assert out["total_turnover"].tolist() == [2e6, 2e6]
    assert out["close"].tolist() == [100.0, 100.0]
    assert frame["volume"].tolist() == [200, 100]


def test_member_rank_download_rejects_empty_and_invalidates_empty_cache(tmp_path):
    from download.getExternal import CoverageCache
    import datetime as dt

    root = tmp_path / "daily"
    cache_dir = root / "member_rank"
    cache_dir.mkdir(parents=True)
    empty_path = cache_dir / "A_long.pkl"
    empty_path.write_bytes(b"")
    with empty_path.open("wb") as stream:
        pd.to_pickle(pd.DataFrame(), stream)

    cache = CoverageCache(root)
    cache._entry("member_rank", "A_long")["coverage"] = [["20220101", "20251231"]]
    cache.flush()
    cache.invalidate_empty("member_rank")
    assert not empty_path.exists()
    assert cache.manifest["items"]["member_rank/A_long"]["coverage"] == []

    cache.fetch(
        "member_rank", "A_long",
        dt.date(2022, 1, 1), dt.date(2022, 1, 2),
        lambda left, right: pd.DataFrame(),
        require_nonempty=True,
    )
    assert not empty_path.exists()
    assert cache.manifest["items"]["member_rank/A_long"]["coverage"] == []


def test_download_rejects_financial_futures():
    from download import getMinutes

    with pytest.raises(SystemExit):
        getMinutes.main(["-t", "20240101-20240102", "--symbols", "IF"])


def test_legacy_contracts_remain_until_their_own_last_quote():
    frame = pd.DataFrame({
        "symbol": ["ME", "ME", "MA", "RB"],
        "date": pd.to_datetime(["2014-06-16", "2014-06-17", "2014-06-17", "2014-06-16"]),
        "contract": ["ME1501", "ME1501", "MA1506", "RB1410"],
    })
    out = D.apply_legacy_contracts(frame)
    old = out.loc[out.contract.eq("ME1501")]
    assert len(old) == 2
    assert old.symbol.eq("MA").all()
    assert set(out.contract) == {"ME1501", "MA1506", "RB1410"}


def test_legacy_totals_keep_successor_lot_units_and_lag_dominant_selection():
    dates = pd.to_datetime(["2014-06-16", "2014-06-17", "2014-06-18"])
    bars = pd.DataFrame({
        "symbol": ["MA"] * 5,
        "contract": ["ME1505", "ME1505", "MA1506", "ME1505", "MA1506"],
        "date": [dates[0], dates[1], dates[1], dates[2], dates[2]],
        "open_interest": [1000.0, 1000.0, 6000.0, 1000.0, 6000.0],
        "volume": [10.0, 10.0, 10.0, 10.0, 10.0],
        "total_turnover": [1.0, 1.0, 1.0, 1.0, 1.0],
    })
    totals = bars.groupby(["symbol", "date"]).agg(
        oi_total=("open_interest", "sum"), volume_total=("volume", "sum"),
        turnover_total=("total_turnover", "sum"))
    multipliers = pd.Series({"ME1505": 50.0, "MA1506": 10.0})
    scaled = D.scale_mixed_multiplier_totals(bars, totals, multipliers)
    assert scaled.loc[("MA", dates[0]), "oi_total"] == 1000 * 5
    assert scaled.loc[("MA", dates[1]), "oi_total"] == 1000 * 5 + 6000
    pd.testing.assert_series_equal(scaled.turnover_total, totals.turnover_total)
    # 旧合约只有零持仓报价时，以及旧报价消失后，量纲都不能再跳一次。
    boundary = bars.iloc[[-2, -1]].copy()
    boundary.loc[boundary.contract.eq("ME1505"), ["open_interest", "volume"]] = 0
    boundary_totals = boundary.groupby(["symbol", "date"]).agg(
        oi_total=("open_interest", "sum"), volume_total=("volume", "sum"),
        turnover_total=("total_turnover", "sum"))
    for sample in (boundary, boundary.loc[boundary.contract.eq("MA1506")]):
        result = D.scale_mixed_multiplier_totals(sample, boundary_totals, multipliers)
        assert result.oi_total.item() == 6000
        assert result.volume_total.item() == 10
    rank1 = pd.Series(["ME1505", "MA1506", "MA1506"], index=dates, name="rank1")
    rank2 = pd.Series([pd.NA, pd.NA, pd.NA], index=dates)
    # 6 月 17 日只能看到 16 日的持仓，新合约还没有前一日持仓，主力仍是 ME1505。
    # 6 月 18 日看到 17 日 MA 的 6 万手 × 10 吨，超过 ME 5 万吨的 1.1 倍，才切换。
    adjusted, second = D.resolve_overlap_dominant(bars, rank1, rank2, "ME", multipliers)
    assert adjusted.tolist() == ["ME1505", "ME1505", "MA1506"]
    assert pd.isna(second.loc[dates[1]])
    assert second.loc[dates[2]] == "ME1505"
    below = bars.copy()
    below.loc[below.contract.eq("MA1506"), "open_interest"] = 1000
    stayed, _second = D.resolve_overlap_dominant(below, rank1, rank2, "ME", multipliers)
    assert stayed.loc[dates[2]] == "ME1505"


def test_legacy_member_ranks_keep_successor_lot_units_and_twenty_names():
    cut = pd.Timestamp("2014-06-17")
    legacy = pd.DataFrame({
        "trading_date": [cut - pd.Timedelta(days=1), cut],
        "symbol": ["ME", "ME"],
        "side": ["long", "long"],
        "rank": [1, 1],
        "member_name": ["旧席位", "旧席位"],
        "volume": [10.0, 10.0],
        "volume_change": [1.0, 1.0],
    })
    current = pd.DataFrame({
        "trading_date": [cut, cut],
        "symbol": ["MA", "MA"],
        "side": ["long", "long"],
        "rank": [1, 2],
        "member_name": ["旧席位", "新席位"],
        "volume": [20.0, 5.0],
        "volume_change": [np.nan, 2.0],
    })
    extra = pd.DataFrame({
        "trading_date": [cut] * 20,
        "symbol": ["MA"] * 20,
        "side": ["short"] * 20,
        "rank": list(range(1, 21)),
        "member_name": [f"空{i:02d}" for i in range(20)],
        "volume": [float(20 - i) for i in range(20)],
        "volume_change": [0.0] * 20,
    })
    current = pd.concat([current, extra], ignore_index=True)
    legacy_short = pd.DataFrame({
        "trading_date": [cut],
        "symbol": ["ME"],
        "side": ["short"],
        "rank": [1],
        "member_name": ["空外"],
        "volume": [100.0],
        "volume_change": [0.0],
    })
    legacy = pd.concat([legacy, legacy_short], ignore_index=True)
    out = D.combine_legacy_member_ranks(current, legacy, "MA", cut, 10.0, 50.0)
    assert out.loc[out.trading_date.lt(cut), "volume"].tolist() == [50]
    same = out.loc[out.member_name.eq("旧席位") & out.trading_date.eq(cut)].iloc[0]
    assert same["volume"] == 10 * 5 + 20
    assert np.isnan(same["volume_change"])
    short = out.loc[out.side.eq("short")]
    assert len(short) == 20
    assert short.loc[short["member_name"].eq("空外"), "rank"].item() == 1
    assert "空19" not in set(short["member_name"])
    no_overlap = D.combine_legacy_member_ranks(
        current, legacy.loc[legacy.trading_date.lt(cut)], "MA", cut, 10., 50.)
    assert no_overlap.loc[no_overlap.trading_date.lt(cut), "volume"].item() == 50
    assert no_overlap.loc[no_overlap.trading_date.eq(cut) & no_overlap.member_name.eq("旧席位"), "volume"].item() == 20


def test_pre_listing_ranks_stored_under_successor_code_use_old_lot_units():
    cut = pd.Timestamp("2012-07-16")
    early = cut - pd.Timedelta(days=3)

    def ranks(day, symbol, volume, change):
        return pd.DataFrame({"trading_date": [day], "symbol": [symbol], "side": ["long"], "rank": [1],
                             "member_name": ["甲"], "volume": [volume], "volume_change": [change]})

    # Before the successor lists, rows filed under OI are still RO positions (5 t/lot, OI is 10 t/lot).
    current = pd.concat([ranks(early, "OI", 100., 4.), ranks(cut, "OI", 30., 1.)], ignore_index=True)
    legacy = ranks(cut, "RO", 98., -2.)
    out = D.combine_legacy_member_ranks(current, legacy, "OI", cut, 10., 5.)
    pre = out.loc[out.trading_date.eq(early)].iloc[0]
    assert (pre["volume"], pre["volume_change"]) == (50., 2.)
    on_cut = out.loc[out.trading_date.eq(cut)].iloc[0]
    assert on_cut["volume"] == 30. + 49.
    assert set(out.symbol) == {"OI"}
    with pytest.raises(ValueError, match="挂牌前"):
        D.combine_legacy_member_ranks(current, ranks(early, "RO", 98., 0.), "OI", cut, 10., 5.)


def test_panel_cache_rebuilds_after_source_replacement_and_universe_change(tmp_path, monkeypatch):
    daily = tmp_path / "research" / "daily"
    (daily / "contracts").mkdir(parents=True)
    source = daily / "contracts" / "AA1101.pkl"
    pd.DataFrame({"value": [1]}).to_pickle(source)
    monkeypatch.setattr(D, "PANEL_DIR", tmp_path / "research" / "panel")
    monkeypatch.setattr(D, "external_root", lambda partition: daily)
    monkeypatch.setattr(C, "execution_dir", lambda partition: tmp_path / "execution")
    builds = []

    def build(partition):
        builds.append(partition)
        return synthetic_panel(symbols=("AA",))

    monkeypatch.setattr(D, "build_daily_panel", build)
    D.load_panel()
    D.load_panel()
    assert len(builds) == 1
    pd.DataFrame({"value": [1, 2]}).to_pickle(source)
    D.load_panel()
    assert len(builds) == 2
    monkeypatch.setitem(C.UNIVERSE, "min_median_daily_turnover_cny", 2e9)
    assert not D.load_panel().eligible.any()
    assert len(builds) == 3


def test_legacy_dominant_does_not_overwrite_successor_days():
    current = pd.Series(["MA1506", "MA1506"], index=pd.to_datetime(["2014-06-17", "2014-06-18"]), name="rank1")
    legacy = pd.Series(["ME1505", "ME1505", "ME1505"], index=pd.to_datetime(["2014-06-16", "2014-06-17", "2014-06-18"]))
    out = D.stitch_legacy_dominant(current, legacy, pd.Timestamp("2014-06-17"))
    assert out.tolist() == ["ME1505", "MA1506", "MA1506"]
    assert str(out.index.min().date()) == "2014-06-16"


def test_build_daily_panel_oos_carries_research_prior_close_across_boundary(tmp_path, monkeypatch):
    res_dates = pd.to_datetime(["2021-12-30", "2021-12-31"])
    oos_dates = pd.to_datetime(["2022-01-04", "2022-01-05"])
    res_df = pd.DataFrame({
        "contract": ["RB2205", "RB2205", "RB2210", "RB2210"],
        "date": list(res_dates) * 2,
        "symbol": ["RB"] * 4,
        "close": [4000.0, 4050.0, 3900.0, 3920.0],
        "total_turnover": [1e9] * 4,
        "open_interest": [1e5] * 4,
        "volume": [1e5] * 4,
    })
    oos_df = pd.DataFrame({
        "contract": ["RB2205", "RB2205", "RB2210", "RB2210"],
        "date": list(oos_dates) * 2,
        "symbol": ["RB"] * 4,
        "close": [4090.5, 4131.405, 3959.2, 3998.792],
        "total_turnover": [1e9] * 4,
        "open_interest": [1e5] * 4,
        "volume": [1e5] * 4,
    })
    monkeypatch.setattr(D, "load_contracts", lambda part="research", **kwargs: res_df if part == "research" else oos_df)
    monkeypatch.setattr(D, "symbols_with_data", lambda part="research": ["RB"])
    monkeypatch.setattr(D, "load_dominant", lambda sym, rank=1, part="research": pd.Series(
        ["RB2205" if rank == 1 else "RB2210"] * 2, index=oos_dates, name=f"rank{rank}",
    ))
    monkeypatch.setattr(D, "external_root", lambda part: tmp_path / part)

    out = D.build_daily_panel("oos")
    assert "roll_yield_ann" not in out
    assert out["date"].tolist() == list(oos_dates)
    assert out.loc[0, "c1_prev_close"] == pytest.approx(4050.0)
    assert out.loc[0, "c2_prev_close"] == pytest.approx(3920.0)
    assert out.loc[0, "ret1"] == pytest.approx(4090.5 / 4050.0 - 1.0)
    assert out.loc[0, "ret2"] == pytest.approx(3959.2 / 3920.0 - 1.0)
