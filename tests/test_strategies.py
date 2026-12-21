import numpy as np
import pandas as pd
import pytest


def test_identity_requires_only_its_own_finite_score(monkeypatch):
    from strategies.member import persist_identity as K
    from strategies.common import hold_cohorts, tail_weights

    dates = pd.bdate_range("2011-01-04", periods=2)
    names = [f"A{i:02d}" for i in range(20)]
    ramp = pd.DataFrame(np.tile(np.arange(20.), (2, 1)), index=dates, columns=names)
    ramp.iloc[0, 0] = np.inf
    signals = {"STICKY_PERSIST_IDENTITY": ramp}
    dominant = pd.DataFrame("AA1105", index=dates, columns=names)
    def load_inputs(*args, **kwargs):
        assert kwargs["partition"] == "oos"
        assert kwargs["names"] == ("STICKY_PERSIST_IDENTITY",)
        return signals, dominant
    monkeypatch.setattr(K, "load_extension_inputs", load_inputs)
    target = K.build_targets(pd.DataFrame(), pd.DataFrame(), dates[0], "oos", 1)
    common = np.isfinite(ramp)
    expected = hold_cohorts(tail_weights(ramp.where(common)))
    pd.testing.assert_frame_equal(target.weights, expected)
    assert target.selection.candidates.tolist() == [19, 20]
    assert target.weights.iloc[0].loc[lambda r: r.gt(0)].index.tolist() == ["A18", "A19"]


def test_cohorts_average_opposing_signals_and_expire_at_both_horizons(monkeypatch):
    from strategies.common import hold_cohorts

    for horizon in (10, 20):
        days = pd.bdate_range("2020-01-01", periods=horizon + 1)
        weights = pd.DataFrame({
            "A": [0.5, -0.5] + [0.0] * (horizon - 1),
            "B": [1.0] + [0.0] * horizon,
        }, index=days)
        held = hold_cohorts(weights, horizon)
        assert held["A"].iloc[0] == pytest.approx(0.5 / horizon)
        assert held["A"].iloc[1:horizon].eq(0).all()
        assert held["A"].iloc[horizon] == pytest.approx(-0.5 / horizon)
        assert held["B"].iloc[:horizon].eq(1 / horizon).all()
        assert held["B"].iloc[horizon] == 0

    from strategies.member_price import sticky_basis_skew as S
    dates = pd.bdate_range("2020-01-01", periods=22)
    score = pd.DataFrame(np.tile(np.arange(20.), (22, 1)), index=dates)
    dominant = pd.DataFrame("AA2005", index=dates, columns=score.columns)
    monkeypatch.setattr(S, "load_sticky_inputs", lambda *a, **kw: (score, dominant))
    monkeypatch.setattr(S, "load_price_factors", lambda *a, **kw: (score, score))
    assert S.HOLDING_DAYS == 10
    default = S.build_targets(pd.DataFrame(), pd.DataFrame(), dates[0], "research", 1)
    monkeypatch.setattr(S, "HOLDING_DAYS", 20)
    twenty = S.build_targets(pd.DataFrame(), pd.DataFrame(), dates[0], "research", 1)
    assert default.weights.abs().sum(axis=1).iloc[9] == pytest.approx(1.)
    assert twenty.weights.abs().sum(axis=1).iloc[9] == pytest.approx(.5)
    assert twenty.weights.abs().sum(axis=1).iloc[19] == pytest.approx(1.)
    monkeypatch.setattr(S, "HOLDING_DAYS", 0)
    with pytest.raises(ValueError, match="正整数"):
        S.build_targets(pd.DataFrame(), pd.DataFrame(), dates[0], "research", 1)


def test_early_sticky_targets_keep_full_2010_feature_warmup_but_no_prior_cohorts(monkeypatch):
    from research.factors import member as M
    from strategies.member import sticky_net
    from strategies.common import HORIZON

    dates = pd.bdate_range("2010-01-04", "2016-01-07")
    names = M.C.COMMODITY_SYMBOLS[:10]
    start = pd.Timestamp("2011-01-04")
    panel = pd.MultiIndex.from_product([dates, names], names=["date", "symbol"]).to_frame(index=False)
    panel = panel.assign(volume_total=100, oi_total=100, turnover_total=1e9,
                         c1_volume=1, ret1=0., c1_contract=panel.symbol + "1105")
    monkeypatch.setattr(M.D, "symbols_with_member_rank", lambda partition: set(names))

    def tables(name, requested_dates, *, top20, partition):
        assert requested_dates.min() == pd.Timestamp("2010-01-04")
        assert len(requested_dates) > 242
        assert top20 and partition == "research"
        value = names.index(name)
        return {"L": pd.DataFrame({"seat": value + 1.}, index=requested_dates),
                "S": pd.DataFrame({"seat": 11. - value}, index=requested_dates),
                "V": pd.DataFrame({"seat": 0.}, index=requested_dates),
                "ranked": pd.Series(True, index=requested_dates)}

    monkeypatch.setattr(M, "member_tables", tables)
    targets = sticky_net.build_targets(panel, pd.DataFrame(), start, "research", 1)
    assert targets.weights.index.min() == start
    assert targets.weights.loc[start].abs().sum() == pytest.approx(1 / HORIZON)


def test_sticky_factor_loader_masks_missing_inputs_and_rejects_sealed_dates(monkeypatch):
    from research.factors import member as M

    dates = pd.bdate_range("2010-12-30", periods=6)
    panel = pd.DataFrame({"date": dates, "symbol": "AL", "volume_total": [100., 100., 0., 100., 100., 100.],
                          "oi_total": [100., 100., 100., np.nan, 100., 100.],
                          "c1_contract": "AL1105"})
    monkeypatch.setattr(M.D, "eligibility", lambda p: pd.Series([False, True, True, True, True, True], index=p.index))
    monkeypatch.setattr(M.D, "symbols_with_member_rank", lambda partition: {"AL"})

    def tables(symbol, requested_dates, *, top20, partition):
        assert symbol == "AL" and requested_dates.equals(dates)
        assert top20 and partition == "research"
        return {"L": pd.DataFrame({"slow": 9., "fast": 2., "one_side": 1.}, index=dates),
                "S": pd.DataFrame({"slow": 3., "fast": 2., "one_side": np.nan}, index=dates),
                "V": pd.DataFrame({"slow": 1., "fast": 100., "one_side": np.nan}, index=dates),
                "ranked": pd.Series([True, True, True, True, False, True], index=dates)}

    monkeypatch.setattr(M, "member_tables", tables)
    start = dates[1]
    sticky, dominant = M.load_sticky_inputs(panel, start, "research", 1)
    assert dominant.index.equals(dates)
    assert dominant.columns.tolist() == ["AL"]
    assert dominant.iloc[:, 0].eq("AL1105").all()
    assert sticky.index.min() == start
    assert sticky.iloc[:, 0].tolist()[0] == pytest.approx(7 / 13)
    assert sticky.iloc[1:4, 0].isna().all()
    assert sticky.iloc[4, 0] == pytest.approx(7 / 13)
    with pytest.raises(M.C.HoldoutViolation):
        M.load_sticky_inputs(panel.assign(date=pd.date_range("2022-01-04", periods=6)), start, "research", 1)




def test_gate_veto_drops_adverse_flow_and_ignores_missing_flow():
    from strategies.common import veto_weights

    names = [f"A{i:02d}" for i in range(20)]
    day = pd.bdate_range("2012-01-02", periods=1)
    score = pd.DataFrame([np.arange(20.)], index=day, columns=names)
    flow = pd.DataFrame([np.arange(20.)], index=day, columns=names)
    flow["A19"] = 0.0     # best identity, flow in the bottom 20%: vetoed long
    flow["A00"] = 100.0   # worst identity, flow in the top 20%: vetoed short
    w = veto_weights(score, flow).iloc[0]
    assert w.loc[w.gt(0)].index.tolist() == ["A18"]
    assert w.loc[w.lt(0)].index.tolist() == ["A01"]
    flow.loc[:, ["A19", "A00"]] = np.nan
    w = veto_weights(score, flow).iloc[0]
    assert w.loc[w.gt(0)].index.tolist() == ["A18", "A19"]


def test_ts_id_breadth_active_normalization_and_breadth_confirmation():
    from research.factors.member import breadth_confirmed, trailing_percentile_signal
    from strategies.member_ts import ts_id_breadth_active_10d
    from strategies.member_ts.ts_id_breadth_active_10d import signal_targets as compute_minimal_pure_ts_targets

    assert ts_id_breadth_active_10d.DIRECTIONAL is True and ts_id_breadth_active_10d.HOLDING_DAYS == 10

    from src.config import HoldoutViolation
    oos_dates = pd.bdate_range("2021-12-01", periods=30)
    with pytest.raises(HoldoutViolation):
        compute_minimal_pure_ts_targets(
            pd.DataFrame({"A": 1.0}, index=oos_dates),
            pd.DataFrame({"A": 0.01}, index=oos_dates),
            pd.DataFrame(True, index=oos_dates, columns=["A"]),
            pd.DataFrame("AA2205", index=oos_dates, columns=["A"]),
            pd.Timestamp("2021-12-20"),
            holding_days=1,
            partition="oos",
        )

    dates = pd.bdate_range("2018-01-02", periods=30)
    cols = ["A", "B", "C"]
    ret1 = pd.DataFrame(0.0, index=dates, columns=cols)
    ret1.iloc[0::2] = 0.01
    ret1.iloc[1::2] = -0.01
    signal = pd.DataFrame({"A": 1.0, "B": -0.5, "C": 0.0}, index=dates)
    eligible = pd.DataFrame(True, index=dates, columns=cols)
    dominant = pd.DataFrame("AA1805", index=dates, columns=cols)

    active = compute_minimal_pure_ts_targets(
        signal, ret1, eligible, dominant, dates[20], holding_days=1, partition="research",
    )
    row_act = active.weights.iloc[-1]
    assert row_act.abs().sum() == pytest.approx(1.0)
    assert row_act["A"] == pytest.approx(2.0 / 3.0)
    assert row_act["B"] == pytest.approx(-1.0 / 3.0)
    assert row_act["C"] == pytest.approx(0.0)

    # 广度确认：同号保留分位信号，反号或为零记 0，任一缺失则缺失。
    hist = pd.bdate_range("2017-01-02", periods=200)
    raw_id = pd.DataFrame({"A": np.r_[np.linspace(-1, 0, 199), 1.0],
                           "B": np.r_[np.linspace(-1, 0, 199), 1.0],
                           "C": np.r_[np.linspace(-1, 0, 199), 1.0],
                           "D": np.r_[np.linspace(-1, 0, 199), 1.0]}, index=hist)
    breadth = pd.DataFrame({"A": 0.3, "B": -0.3, "C": 0.0, "D": np.nan}, index=hist)
    last = breadth_confirmed(trailing_percentile_signal(raw_id), breadth).iloc[-1]
    assert last["A"] == pytest.approx(1.0)
    assert last["B"] == 0.0 and last["C"] == 0.0
    assert np.isnan(last["D"])


def test_identity_basis_skew_ranks_three_factors(monkeypatch):
    from strategies.member_price import identity_basis_skew as I
    from strategies.common import hold_cohorts, tail_weights

    dates = pd.bdate_range("2011-01-04", periods=3)
    names = [f"A{i:02d}" for i in range(20)]
    ramp = pd.DataFrame(np.tile(np.arange(20.), (3, 1)), index=dates, columns=names)
    identity = ramp.copy()
    identity.iloc[:, 0] = np.nan
    dominant = pd.DataFrame("AA1105", index=dates, columns=names)

    def load_inputs(*args, **kwargs):
        assert kwargs["partition"] == "oos"
        return {"STICKY_PERSIST_IDENTITY": identity}, dominant
    monkeypatch.setattr(I, "load_extension_inputs", load_inputs)
    monkeypatch.setattr(I, "load_price_factors", lambda *a, **kw: (ramp, ramp))

    base = I.build_targets(pd.DataFrame(), pd.DataFrame(), dates[0], "oos", 1)
    assert base.selection.candidates_per_day.iloc[0] == 19
    expected = hold_cohorts(tail_weights(ramp.where(identity.notna())))
    pd.testing.assert_frame_equal(base.weights, expected, check_freq=False)
    assert base.weights.iloc[0].loc[lambda r: r.gt(0)].index.tolist() == ["A18", "A19"]
    assert base.weights.iloc[0].loc[lambda r: r.lt(0)].index.tolist() == ["A01", "A02"]

