"""现行因子、标签和跨品种残差的合成数据测试。"""
import numpy as np
import pandas as pd
import pytest


def test_forward_return_uses_signal_day_contract_at_next_two_opens():
    from research.ic.study import forward_open_returns, return_matrix, forward_returns

    days = pd.DatetimeIndex(["2021-12-24", "2021-12-27", "2021-12-28", "2021-12-29"])
    dominant = pd.Series(["OLD", "NEW", "LATER", "LATER"], index=days)
    opens = pd.Series([100.0, 108.0, 400.0, 420.0], index=pd.MultiIndex.from_tuples(
        [("OLD", days[1]), ("OLD", days[2]), ("NEW", days[2]), ("NEW", days[3])]))
    labels = forward_open_returns(dominant, opens)
    assert labels.at[days[0], "entry_contract"] == "OLD"
    assert labels.at[days[0], "forward_return"] == pytest.approx(.08)
    assert labels.iloc[-2:]["forward_return"].isna().all()
    forward = forward_returns(return_matrix(dominant.to_frame("A"), opens), 1)
    assert forward.iloc[0, 0] == pytest.approx(.08)
    assert forward.iloc[1, 0] == pytest.approx(.05)
    assert forward.iloc[-2:].isna().all().all()


def test_multi_day_forward_return_compounds_only_complete_windows():
    from research.ic.study import forward_returns

    dates = pd.bdate_range("2021-12-01", periods=10)
    returns = pd.DataFrame({"A": [0.9, .01, .02, .03, .04, .05, .06, .07, .08, .09]}, index=dates)
    forward = forward_returns(returns, 5)
    assert forward.iloc[0, 0] == pytest.approx(np.prod([1.01, 1.02, 1.03, 1.04, 1.05]) - 1)
    assert forward.iloc[-5:].isna().all().all()
    returns.iloc[4, 0] = np.nan
    assert pd.isna(forward_returns(returns, 5).iloc[0, 0])


def test_basis_momentum_needs_full_window_on_both_contracts():
    from research.factors.price import basis_momentum

    days = pd.bdate_range("2020-01-01", periods=5)
    ret1 = pd.DataFrame({"A": [.01, .01, .01, .01, .01]}, index=days)
    ret2 = pd.DataFrame({"A": [0.0, 0.0, np.nan, 0.0, 0.0]}, index=days)
    out = basis_momentum(ret1, ret2, window=2)
    assert np.isnan(out.iloc[0, 0]) and np.isnan(out.iloc[2, 0]) and np.isnan(out.iloc[3, 0])
    assert out.iloc[1, 0] == pytest.approx(1.01 ** 2 - 1)
    assert out.iloc[4, 0] == pytest.approx(1.01 ** 2 - 1)


def test_sticky_net_share_keeps_low_turnover_and_one_sided_seats():
    from research.factors.member import sticky_net_share

    days = pd.bdate_range("2020-01-01", periods=2)
    cols = ["STICKY_LONG", "ONE_SIDED_SHORT", "CHURNER"]
    market = pd.DataFrame({"volume": [100.0, 100.0], "oi": [200.0, 200.0]}, index=days)
    tables = {
        "L": pd.DataFrame([[40.0, np.nan, 20.0], [np.nan, np.nan, np.nan]], index=days, columns=cols),
        "S": pd.DataFrame([[10.0, 30.0, 10.0], [np.nan, np.nan, np.nan]], index=days, columns=cols),
        "V": pd.DataFrame([[10.0, np.nan, 50.0], [np.nan, np.nan, np.nan]], index=days, columns=cols),
        "ranked": pd.Series([True, False], index=days),
    }
    out = sticky_net_share(tables, market)
    assert out.loc[days[0], "STICKY_NET_SHARE"] == pytest.approx(0.0)
    assert out.loc[days[0], "SPEC_NET_SHARE"] == pytest.approx(10.0 / 30.0)
    assert np.isnan(out.loc[days[1], "STICKY_NET_SHARE"])


def test_top20_peer_threshold_and_sticky_flow_disclosure_rule():
    from research.factors.member import extension_factors

    days = pd.bdate_range("2020-01-02", periods=2)
    seats = ["a", "b", "c", "d"]
    frame = lambda row: pd.DataFrame([row, row], index=days, columns=seats)
    tables = {
        "L": frame([20., 30., 10., 40.]), "S": frame([10., 10., 30., np.nan]),
        "V": frame([3., 20., 40., np.nan]),
        "dL": frame([1., 2., 3., 4.]), "dS": frame([0., 1., 1., np.nan]),
        "ranked": pd.Series(True, index=days),
    }
    tables["dS"].iloc[1, 0] = np.nan
    market = pd.DataFrame({"oi": 100., "volume": 1000.}, index=days)
    out = extension_factors(tables, market, pd.Series(0., index=days))
    # V/(L+S): a .1, b .5, c 1.0, d off the volume list; median .5 marks b, c as high turnover.
    assert out.loc[days[0], "STICKY_TOP20"] == pytest.approx((10. + 40.) / (30. + 40.))
    # Market turnover 10 leaves every seat sticky; a's missing dS on day 2 poisons the flow.
    assert out.loc[days[0], "STICKY_FLOW"] == pytest.approx((10. - 2.) / 100.)
    assert np.isnan(out.loc[days[1], "STICKY_FLOW"])


def test_extension_factors_use_only_information_known_at_the_close():
    from research.factors.member import extension_factors

    rng = np.random.default_rng(3)
    days = pd.bdate_range("2015-01-02", periods=320)
    seats = [f"m{i}" for i in range(8)]
    draw = lambda: pd.DataFrame(rng.uniform(1, 50, (320, 8)), index=days, columns=seats)
    tables = {"L": draw(), "S": draw(), "V": draw(), "dL": draw() - 25, "dS": draw() - 25,
              "ranked": pd.Series(True, index=days)}
    market = pd.DataFrame({"oi": rng.uniform(400, 600, 320), "volume": rng.uniform(2000, 3000, 320)}, index=days)
    returns = pd.Series(rng.normal(0, .01, 320), index=days)
    base = extension_factors(tables, market, returns)
    cut = 300
    later = {key: value.copy() for key, value in tables.items()}
    for key in ("L", "S", "V", "dL", "dS"):
        later[key].iloc[cut + 1:] = rng.uniform(1, 50, later[key].iloc[cut + 1:].shape)
    moved_market = market.copy()
    moved_market.iloc[cut + 1:] *= 3
    moved_returns = returns.copy()
    moved_returns.iloc[cut:] = .5
    shifted = extension_factors(later, moved_market, moved_returns)
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], shifted.iloc[:cut + 1])
    assert base[["STICKY_Z250", "STICKY_IDENTITY", "SEAT_SKILL_NET"]].iloc[cut].notna().all()
    pd.testing.assert_series_equal(base.STICKY_FLOW5, base.STICKY_FLOW.rolling(5, min_periods=5).mean(),
                                   check_names=False)


def test_extension_factor_subset_matches_full_computation():
    from research.factors.member import CROWDING_META, extension_factors

    rng = np.random.default_rng(5)
    days = pd.bdate_range("2015-01-02", periods=300)
    seats = [f"m{i}" for i in range(8)]
    draw = lambda: pd.DataFrame(rng.uniform(1, 50, (300, 8)), index=days, columns=seats)
    tables = {"L": draw(), "S": draw(), "V": draw(), "dL": draw() - 25, "dS": draw() - 25,
              "ranked": pd.Series(rng.uniform(size=300) > .1, index=days)}
    market = pd.DataFrame({"oi": rng.uniform(400, 600, 300), "volume": rng.uniform(2000, 3000, 300)}, index=days)
    full = extension_factors(tables, market)
    for names in (("STICKY_PERSIST_IDENTITY",), ("STICKY_FLOW5", "STICKY_PERSIST_IDENTITY"),
                  (next(iter(CROWDING_META)), "STICKY_Z250")):
        pd.testing.assert_frame_equal(extension_factors(tables, market, names=names), full[list(names)])
    with pytest.raises(KeyError):
        extension_factors(tables, market, names=("NOT_A_FACTOR",))


def test_persist_identity_requires_both_seat_conditions():
    from research.factors.member import extension_factors

    days = pd.bdate_range("2015-01-02", periods=200)
    seats = ["persist_sticky", "persist_active", "flipper_sticky"]
    flip = np.where(np.arange(200) % 2 == 0, 1., -1.)
    tables = {
        "L": pd.DataFrame({"persist_sticky": 30., "persist_active": 20., "flipper_sticky": 10. + 5 * flip}, index=days),
        "S": pd.DataFrame({"persist_sticky": 10., "persist_active": 5., "flipper_sticky": 10. - 5 * flip}, index=days),
        "V": pd.DataFrame({"persist_sticky": 1., "persist_active": 500., "flipper_sticky": 1.}, index=days),
        "dL": pd.DataFrame(0., index=days, columns=seats), "dS": pd.DataFrame(0., index=days, columns=seats),
        "ranked": pd.Series(True, index=days),
    }
    market = pd.DataFrame({"oi": 1000., "volume": 1000.}, index=days)
    out = extension_factors(tables, market)
    # Only persist_sticky is both persistent in direction and sticky over its listed history.
    assert out.STICKY_PERSIST_IDENTITY.iloc[-1] == pytest.approx(20. / 40.)
    assert out.SEAT_SKILL_NET.isna().all()
    # Preserve the evaluated implementation: the direction rolling mean needs
    # 20 valid listed days, despite the separate 15-of-20 presence threshold.
    for side in ("L", "S"):
        tables[side].loc[days[-3], "persist_sticky"] = np.nan
    assert np.isnan(extension_factors(tables, market).STICKY_PERSIST_IDENTITY.iloc[-1])


def test_sticky_composition_counts_unlisted_holdings_inside_the_sticky_group():
    from research.factors.member import sticky_composition

    days = pd.bdate_range("2015-01-02", periods=2)
    seats = ["listed_slow", "unlisted", "fast"]
    tables = {
        "L": pd.DataFrame({"listed_slow": 30., "unlisted": 10., "fast": 40.}, index=days),
        "S": pd.DataFrame({"listed_slow": 10., "unlisted": np.nan, "fast": 20.}, index=days),
        "V": pd.DataFrame({"listed_slow": 1., "unlisted": np.nan, "fast": 500.}, index=days),
        "dL": pd.DataFrame(0., index=days, columns=seats), "dS": pd.DataFrame(0., index=days, columns=seats),
        "ranked": pd.Series([True, False], index=days),
    }
    market = pd.DataFrame({"oi": 1000., "volume": 1000.}, index=days)
    out = sticky_composition(tables, market)
    assert out.UNLISTED_STICKY_SHARE.iloc[0] == pytest.approx(10. / 50.)
    assert out.STICKY_GROSS_SHARE.iloc[0] == pytest.approx(50. / 110.)
    assert out.iloc[1].isna().all()


def rank_tables():
    dates = pd.bdate_range('2010-01-04', periods=2)
    columns = ['a', 'b', 'offlist']
    values = {'L': [40., 20., np.nan], 'S': [10., 15., np.nan],
              'V': [20., 30., 50.], 'dL': [5., 2., np.nan], 'dS': [-1., -1., np.nan]}
    tables = {key: pd.DataFrame([row, row], index=dates, columns=columns)
              for key, row in values.items()}
    tables['ranked'] = pd.Series(True, index=dates)
    market = pd.DataFrame({'oi': 100., 'volume': 100.}, index=dates)
    return tables, market


@pytest.mark.parametrize('side', ['L', 'S'])
def test_partial_missing_disclosed_changes_poison_the_side_and_signal(side):
    from research.factors.member import daily_position_flow, spider_signal, disclosed_change_sum, profile_factors

    tables, market = rank_tables()
    tables[f'd{side}'].iloc[0, 1] = np.nan
    assert pd.isna(daily_position_flow(tables, market.oi).iloc[0])
    assert pd.isna(spider_signal(tables, active_only=False).iloc[0])
    assert pd.isna(spider_signal(tables, active_only=True).iloc[0])
    profiles = profile_factors(tables, market)
    assert pd.isna(profiles.FLOW_CONTROL.iloc[0])
    assert pd.isna(disclosed_change_sum(tables, side).iloc[0])
    other = 'S' if side == 'L' else 'L'
    assert disclosed_change_sum(tables, other).iloc[0] == pytest.approx(-2. if side == 'L' else 7.)


def test_structural_offlist_missing_does_not_poison_and_stray_changes_are_ignored():
    from research.factors.member import daily_position_flow, spider_signal

    tables, market = rank_tables()
    assert daily_position_flow(tables, market.oi).iloc[0] == pytest.approx(.09)
    assert spider_signal(tables, active_only=False).iloc[0] == 1
    tables['dL'].loc[:, 'offlist'] = -1000.
    tables['dS'].loc[:, 'offlist'] = 1000.
    assert daily_position_flow(tables, market.oi).iloc[0] == pytest.approx(.09)
    assert spider_signal(tables, active_only=False).iloc[0] == 1

    tables, market = rank_tables()
    tables['dL'].iloc[:, :2] = 0.
    tables['dS'].iloc[:, :2] = 0.
    assert daily_position_flow(tables, market.oi).iloc[0] == 0
    assert spider_signal(tables, active_only=False).iloc[0] == 0
    tables['L'].iloc[:] = np.nan
    assert pd.isna(daily_position_flow(tables, market.oi).iloc[0])
    assert pd.isna(spider_signal(tables, active_only=False).iloc[0])


def test_active_intersection_ignores_inactive_unknown_changes_but_needs_each_side():
    from research.factors.member import spider_signal

    tables, _ = rank_tables()
    tables['V'].loc[:, 'b'] = np.nan
    tables['dL'].loc[:, 'b'] = np.nan
    assert pd.isna(spider_signal(tables, active_only=False).iloc[0])
    assert spider_signal(tables, active_only=True).iloc[0] == 1
    tables['S'].loc[:, 'a'] = np.nan
    assert pd.isna(spider_signal(tables, active_only=True).iloc[0])


def contract_ranks():
    dates = pd.bdate_range('2010-01-04', periods=2)
    ranks = pd.DataFrame([
        {'trading_date': date, 'contract': 'A1001', 'side': side,
         'member_name': member, 'volume': volume, 'volume_change': change}
        for date in dates
        for side, member, volume, change in [
            ('long', 'a', 40., 5.), ('long', 'b', 20., 2.),
            ('short', 'a', 10., -1.), ('short', 'b', 15., -1.)]
    ])
    contracts = pd.DataFrame({'date': dates, 'contract': 'A1001', 'open_interest': 100.})
    return ranks, contracts, dates


def test_contract_partial_missing_change_keeps_net_share_but_no_direction():
    from research.factors.member import kaiyuan

    ranks, contracts, dates = contract_ranks()
    ranks.loc[1, 'volume_change'] = np.nan
    out = kaiyuan(ranks, contracts, dates)
    assert pd.isna(out.K_DB.iloc[0])
    assert out.K_DS.iloc[0] == -2
    assert pd.isna(out.SPIDER_FREE.iloc[0])
    assert pd.isna(out.SPIDER_HOLIDAY.iloc[0])
    assert out.K_NET_SHARE.iloc[0] == pytest.approx(.35)
    assert out.SPIDER_FREE.iloc[1] == 1

    ranks, contracts, dates = contract_ranks()
    ranks.loc[1, 'volume'] = np.nan
    ranks['volume_change'] = 0.
    out = kaiyuan(ranks, contracts, dates)
    assert pd.isna(out.K_NET_SHARE.iloc[0])
    assert out.K_DB.iloc[0] == out.K_DS.iloc[0] == 0
    assert out.SPIDER_FREE.iloc[0] == 0


def fixture(days=65):
    dates = pd.bdate_range('2010-01-04', periods=days)
    columns = ['a', 'b', 'c']
    values = {'L': [90., 10., 60.], 'S': [10., 90., 40.],
              'V': [10., 500., np.nan], 'dL': [1., 4., 3.], 'dS': [1., 2., 1.]}
    tables = {key: pd.DataFrame(np.tile(row, (days, 1)), index=dates, columns=columns)
              for key, row in values.items()}
    tables['ranked'] = pd.Series(True, index=dates)
    market = pd.DataFrame({'oi': 1000., 'volume': 1000.}, index=dates)
    return tables, market


def test_temporal_profiles_require_full_history_and_reset_on_absence():
    from research.factors.member import profile_factors

    tables, market = fixture(85)
    # b alternates direction; a and c stay directionally stable.
    tables['L'].loc[tables['L'].index[1::2], 'b'] = 90.
    tables['S'].loc[tables['S'].index[1::2], 'b'] = 10.
    out = profile_factors(tables, market)
    assert out.RUN_LONG.iloc[:19].isna().all()
    assert out.RUN_LONG.iloc[19] == pytest.approx(.6)
    assert out.DIR_STABLE.iloc[:19].isna().all()
    assert out.DIR_STABLE.iloc[19] == pytest.approx(.5)
    tables['L'].iloc[25, :] = np.nan
    tables['S'].iloc[25, :] = np.nan
    out = profile_factors(tables, market)
    assert pd.isna(out.RUN_LONG.iloc[44])
    assert out.RUN_LONG.iloc[45] == pytest.approx(.6)
    assert pd.isna(out.DIR_STABLE.iloc[44])
    assert out.DIR_STABLE.iloc[45] == pytest.approx(.5)
    tables['ranked'].iloc[60] = False
    out = profile_factors(tables, market)
    assert out.iloc[60].isna().all()
    assert pd.isna(out.RUN_LONG.iloc[79])
    assert out.RUN_LONG.iloc[80] == pytest.approx(1 / 15)


def test_imputation_changes_values_with_original_membership_fixed():
    from research.factors.member import profile_factors

    tables, market = fixture(1)
    tables['L'].iloc[0] = [90., 10., np.nan]
    tables['S'].iloc[0] = [np.nan, 90., np.nan]
    tables['V'].iloc[0] = [100., 500., 10000.]
    out = profile_factors(tables, market)
    for fraction in ('00', '50', '80', '100'):
        assert pd.isna(out[f'IMP{fraction}_STICKY'].iloc[0])
        # a and b remain spec; invisible c must never enter the denominator.
        denominator = {'00': 190, '50': 235, '80': 262, '100': 280}[fraction]
        numerator = {'00': 10, '50': -35, '80': -62, '100': -80}[fraction]
        assert out[f'IMP{fraction}_SPEC'].iloc[0] == pytest.approx(numerator / denominator)
    tables['S'].iloc[:] = np.nan
    out = profile_factors(tables, market)
    assert out.IMP00_SPEC.iloc[0] == out.SPEC_NET_SHARE.iloc[0] == 1
    for pct in ('50', '80', '100'):
        assert pd.isna(out[f'IMP{pct}_SPEC'].iloc[0])


def test_flows_require_disclosure_and_keep_full_five_day_warmup():
    from research.factors.member import profile_factors

    tables, market = fixture(8)
    out = profile_factors(tables, market)
    assert out.FLOW_CONTROL.iloc[0] == pytest.approx(.004)
    assert out.NEG_SHORT_FLOW.iloc[0] == pytest.approx(-.004)
    assert out.FLOW_MA5.iloc[:4].isna().all()
    assert out.FLOW_MA5.iloc[4] == pytest.approx(.004)
    assert out.FLOW_CHANGE5.iloc[:5].isna().all()
    assert out.FLOW_CHANGE5.iloc[5] == 0
    tables['dS'].iloc[1, 2] = np.nan
    out = profile_factors(tables, market)
    assert pd.isna(out.FLOW_CONTROL.iloc[1])
    assert pd.isna(out.NEG_SHORT_FLOW.iloc[1])
    assert pd.isna(out.FLOW_MA5.iloc[5])
    assert pd.isna(out.FLOW_CHANGE5.iloc[6])
    tables['ranked'].iloc[2] = False
    out = profile_factors(tables, market)
    assert pd.isna(out.FLOW_MA5.iloc[6])
    assert out.FLOW_MA5.iloc[7] == pytest.approx(.004)


def test_prefix_matches_full_history_and_empty_ranks_remain_unknown():
    from research.factors.member import profile_factors

    tables, market = fixture(70)
    full = profile_factors(tables, market)
    prefix = profile_factors({key: frame.iloc[:60].copy() for key, frame in tables.items()},
                             market.iloc[:60].copy())
    pd.testing.assert_frame_equal(full.iloc[:60], prefix)
    for name in ('L', 'S', 'V', 'dL', 'dS'):
        tables[name].iloc[:] = np.nan
    assert profile_factors(tables, market).isna().all().all()


def test_rank_time_series_has_same_spearman_estimate_and_hac_inference():
    from research.ic.statistics import rank_time_series
    from scipy.stats import spearmanr

    rng = np.random.default_rng(9)
    dates = pd.bdate_range('2011-01-04', periods=200)
    x = pd.Series(rng.normal(size=200), index=dates)
    y = x + rng.normal(size=200)
    x.iloc[10] = np.nan
    result = rank_time_series(x, y, 20)
    assert result['ic'] == pytest.approx(spearmanr(x, y, nan_policy='omit').statistic)
    assert result['n_pairs'] == 199
    assert result['ci_low'] < result['ic'] < result['ci_high']
    assert result['p'] < .05
    assert np.isnan(rank_time_series(x.iloc[:30], y.iloc[:30], 20)['ic'])


def test_fixed_bh_preserves_unavailable_hypotheses(tmp_path):
    from research.ic.statistics import fixed_bh

    out = fixed_bh(pd.Series([.01, np.nan, .04]))
    assert out.iloc[0] == pytest.approx(.03)
    assert out.iloc[2] == pytest.approx(.06)
    assert pd.isna(out.iloc[1])
    from research.member.review import save_factor_view
    full = pd.DataFrame({"factor": ["retained", "retired"], "q_primary": [.06, .001]})
    view = save_factor_view(full, tmp_path, 'ic.csv', {'retained'})
    assert view.factor.tolist() == ['retained']
    assert view.q_primary.tolist() == [.06]
    assert pd.read_csv(tmp_path / 'ic.csv').factor.tolist() == ['retained']
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'full_ic.csv'), full)
    assert not (tmp_path / 'history').exists()


def test_imputation_comparison_uses_same_pairs_within_each_group():
    from research.member.review import matched_imputations, evaluate_factors, retained_profile_summary

    dates = pd.bdate_range('2011-01-04', periods=150)
    rng = np.random.default_rng(18)
    x = pd.DataFrame(rng.normal(size=(150, 8)), index=dates)
    scores = {f'IMP{pct}_{group}':x.copy() for group in ('STICKY','SPEC') for pct in ('00','50','80','100')}
    scores['IMP80_STICKY'].iloc[0,0] = np.nan
    matched = matched_imputations(scores)
    labels = {10:x}
    meta = {name:{'sign':1,'family':'imputation','description':'synthetic'} for name in scores}
    summary, daily, _ = evaluate_factors(matched, labels, meta)
    full = summary.loc[summary.period.eq('2011-2021')]
    assert full.loc[full.factor.str.endswith('STICKY'),'days'].eq(149).all()
    profiles = retained_profile_summary({"RUN_LONG": x, "DIR_STABLE": x}, labels)
    assert profiles[["q_primary", "q_all"]].isna().all().all()
    assert profiles.inference_role.eq("post_selection_descriptive_only").all()
    assert profiles.loc[profiles.period.eq("2011-2021"), "days"].eq(150).all()
    assert full.loc[full.factor.str.endswith('SPEC'),'days'].eq(150).all()
    assert daily.loc[daily.factor.str.endswith('STICKY') & daily.date.eq(dates[0]),'ic'].isna().all()


def test_redefinition_factors_separate_persistence_purity_and_adjust():
    from research.factors.member import redefinition_factors

    dates = pd.bdate_range('2011-01-04', periods=25)
    tables = {
        'L': pd.DataFrame({'PERSIST_PURE': 40., 'BALANCED': 50., 'CHURNER': 10.}, index=dates),
        'S': pd.DataFrame({'PERSIST_PURE': 5., 'BALANCED': 40., 'CHURNER': 10.}, index=dates),
        'V': pd.DataFrame({'PERSIST_PURE': np.nan, 'BALANCED': np.nan, 'CHURNER': 100.}, index=dates),
        'dL': pd.DataFrame({'PERSIST_PURE': 1., 'BALANCED': 10., 'CHURNER': 8.}, index=dates),
        'dS': pd.DataFrame({'PERSIST_PURE': 0., 'BALANCED': 10., 'CHURNER': 8.}, index=dates),
        'ranked': pd.Series(True, index=dates),
    }
    market = pd.DataFrame({'oi': 200., 'volume': 200.}, index=dates)
    out = redefinition_factors(tables, market).iloc[-1]
    assert np.isfinite(out['STICKY_PERSIST'])
    assert out['STICKY_PERSIST_PURE'] == pytest.approx(35. / 45.)
    assert out['STICKY_UNILATERAL'] == pytest.approx(35. / 45.)
    assert out['STICKY_LOW_ADJUST'] == pytest.approx(45. / 135.)


def test_cumulative_ic_chart_is_written(tmp_path):
    from research.member.review import plot_cumulative_ic

    dates = pd.bdate_range('2014-01-02', periods=600)
    rng = np.random.default_rng(3)
    rows = [pd.DataFrame(dict(date=dates, factor=factor, horizon=h, period='2011-2021',
                              ic=np.where(rng.random(len(dates)) < .05, np.nan, rng.normal(.02, .1, len(dates)))))
            for factor in ('IMP00_STICKY', 'IMP00_SPEC') for h in (1, 5, 10, 20)]
    out = tmp_path / 'cumulative_ic.png'
    plot_cumulative_ic(pd.concat(rows, ignore_index=True), out)
    assert out.is_file() and out.stat().st_size > 0


def test_rank_composite_averages_percentile_ranks_on_common_names():
    from research.factors.member import rank_composite

    a = pd.DataFrame([[1., 2., 3., 4.]], columns=list("wxyz"))
    b = pd.DataFrame([[4., 3., np.nan, 1.]], columns=list("wxyz"))
    combined = rank_composite(a, b)
    assert np.isnan(combined.loc[0, "y"])
    assert combined.loc[0, ["w", "x", "z"]].tolist() == pytest.approx([(1 / 3 + 1) / 2, (2 / 3 + 2 / 3) / 2, (1 + 1 / 3) / 2])


def test_trailing_percentile_signal_excludes_today_and_needs_history():
    from research.factors.member import trailing_percentile_signal

    days = pd.bdate_range("2015-01-02", periods=8)
    frame = pd.DataFrame({"A": [1., 2., 3., 4., np.nan, 2., 9., 0.]}, index=days)
    out = trailing_percentile_signal(frame, window=4, min_history=3)["A"]
    assert out.iloc[:3].isna().all()          # fewer than 3 prior values
    assert out.iloc[3] == 1.0                  # 4 above all of 1, 2, 3
    assert np.isnan(out.iloc[4])               # today missing
    # Day 5 history is 2, 3, 4, NaN: 2 ties with one value -> p = 0.5 / 3.
    assert out.iloc[5] == pytest.approx(2 * (0.5 / 3) - 1)
    assert out.iloc[6] == 1.0 and out.iloc[7] == -1.0
    changed = frame.copy()
    changed.iloc[5:] = 100.
    pd.testing.assert_series_equal(trailing_percentile_signal(changed, 4, 3)["A"].iloc[:5], out.iloc[:5])


def test_timeseries_divergence_keeps_flow_only_against_price():
    from research.factors.member import TS_DIV_DAYS, timeseries_factors

    rng = np.random.default_rng(7)
    days = pd.bdate_range("2014-01-02", periods=400)
    identity = pd.DataFrame({"A": rng.normal(size=400)}, index=days)
    flow = pd.DataFrame({"A": rng.normal(size=400)}, index=days)
    ret1 = pd.DataFrame({"A": rng.normal(0, .01, size=400)}, index=days)
    ret1.iloc[350, 0] = np.nan
    out = timeseries_factors(identity, flow, ret1)
    ret5 = np.expm1(np.log1p(ret1["A"]).rolling(TS_DIV_DAYS, min_periods=TS_DIV_DAYS).sum())
    flow_signal, div = out["TS_FLOW5"]["A"], out["TS_FLOW_DIV"]["A"]
    both = flow_signal.notna() & ret5.notna()
    against = both & (np.sign(flow_signal) == -np.sign(ret5))
    assert div[against].equals(flow_signal[against])
    assert div[both & ~against].eq(0).all()
    assert div[~both].isna().all()
    assert div.iloc[350:350 + TS_DIV_DAYS].isna().all()
    # Look-ahead: replacing data after a cut leaves every earlier signal unchanged.
    cut = 300
    later = {name: frame.copy() for name, frame in (("i", identity), ("f", flow), ("r", ret1))}
    for frame in later.values():
        frame.iloc[cut + 1:] = 0.5
    moved = timeseries_factors(later["i"], later["f"], later["r"])
    for name in out:
        pd.testing.assert_frame_equal(moved[name].iloc[:cut + 1], out[name].iloc[:cut + 1])


def test_sticky_flow_breadth_is_signed_and_requires_complete_expected_changes():
    from research.factors.member import sticky_flow_breadth

    days = pd.bdate_range("2020-01-02", periods=2)
    seats = ["a", "b", "offlist"]
    table = lambda rows: pd.DataFrame(rows, index=days, columns=seats)
    tables = {
        "L": table([[10., 20., np.nan], [10., 20., np.nan]]),
        "S": table([[5., 15., np.nan], [5., 15., np.nan]]),
        "V": table([[1., 1., np.nan], [1., 1., np.nan]]),
        "dL": table([[1., 0., 100.], [1., 0., 100.]]),
        "dS": table([[-1., 0., -100.], [np.nan, 0., -100.]]),
        "ranked": pd.Series(True, index=days),
    }
    market = pd.DataFrame({"oi": 100., "volume": 1000.}, index=days)

    breadth = sticky_flow_breadth(tables, market)
    assert breadth.iloc[0] == pytest.approx(.5)
    assert np.isnan(breadth.iloc[1])

    neutral = {key: value.copy() for key, value in tables.items()}
    neutral["dL"] = neutral["dL"].fillna(0.) * 0.
    neutral["dS"] = neutral["dS"].fillna(0.) * 0.
    assert sticky_flow_breadth(neutral, market).iloc[0] == 0.

    one_sided = {key: value.copy() for key, value in tables.items()}
    one_sided["S"] = one_sided["S"] * np.nan
    one_sided["V"] = one_sided["V"] * np.nan
    assert sticky_flow_breadth(one_sided, market).isna().all()


def test_timeseries_flow_experiment_uses_fixed_windows_and_no_future_values():
    from research.factors.member import timeseries_flow_experiment_factors

    days = pd.bdate_range("2020-01-02", periods=40)
    flow = pd.DataFrame({"A": np.arange(40, dtype=float)}, index=days)
    breadth = pd.DataFrame({"A": np.tile([-1., 0., 1., 0.], 10)}, index=days)
    signals = timeseries_flow_experiment_factors(flow, breadth, window=8, min_history=4)

    assert signals["TS_FLOW_ACCEL"].iloc[:23].isna().all().all()
    assert signals["TS_FLOW_ACCEL"].iloc[23, 0] == pytest.approx(0.)
    assert signals["TS_FLOW_BREADTH"].iloc[:4].isna().all().all()
    assert signals["TS_FLOW_BREADTH"].iloc[4:].notna().all().all()

    cut = 30
    changed_flow = flow.copy()
    changed_breadth = breadth.copy()
    changed_flow.iloc[cut + 1:] = -100.
    changed_breadth.iloc[cut + 1:] = 100.
    changed = timeseries_flow_experiment_factors(changed_flow, changed_breadth, window=8, min_history=4)
    for name in signals:
        pd.testing.assert_frame_equal(signals[name].iloc[:cut + 1], changed[name].iloc[:cut + 1])


def test_ols_hac_intercept_only_matches_mean_inference():
    from research.ic.statistics import mean_inference, ols_hac

    rng = np.random.default_rng(3)
    y = pd.Series(rng.normal(.001, .01, 500)).cumsum().diff().fillna(0)
    empty = pd.DataFrame(index=y.index)
    fit = ols_hac(y, empty, 20)
    stats = mean_inference(y, 20)
    assert fit.loc["const", "coef"] == pytest.approx(stats["mean_ic"])
    assert fit.loc["const", "se"] == pytest.approx(stats["hac_se"])
    x = pd.DataFrame({"m": rng.normal(size=500)}, index=y.index)
    beta = ols_hac(2 * x["m"] + .5, x, 5)
    assert beta.loc["m", "coef"] == pytest.approx(2) and beta.loc["const", "coef"] == pytest.approx(.5)


def test_economic_bridge_runs_without_a_settings_file(tmp_path, monkeypatch):
    from research.member import economic_bridge as M

    out = tmp_path / "fresh"
    monkeypatch.setattr(M, "OUT", out)

    def build(jobs):
        assert out.is_dir()
        assert not list(out.iterdir())
        raise RuntimeError("synthetic builder reached")

    monkeypatch.setattr(M, "build_inputs", build)
    with pytest.raises(RuntimeError, match="synthetic builder reached"):
        M.run(1)


def test_economic_signals_keep_neutral_zero_and_require_common_known_states():
    from research.member.economic_bridge import economic_signals

    dates = pd.bdate_range("2018-01-02", periods=40)
    identity = pd.DataFrame(.8, index=dates, columns=["A", "B"])
    raw_breadth = identity * 0 + 1.
    ret = identity * 0
    raw_breadth.iloc[-2, 0] = -1.
    raw_breadth.iloc[-3, 0] = 0.
    raw_breadth.iloc[-1, 0] = np.nan
    identity.iloc[-1, 1] = np.nan
    scores, common, vol = economic_signals(identity, raw_breadth, ret)
    assert scores["EB_ID_BREADTH"].iloc[-3:-1, 0].eq(0).all()
    assert scores["EB_ID_LINEAR"].iloc[-2, 0] == .8
    assert scores["EB_ID_BREADTH"].iloc[-4, 0] == .8
    assert not common.iloc[-1].any()
    assert all(x.iloc[-1].isna().all() for x in scores.values())
    assert not common.iloc[:19].any().any()
    assert vol.iloc[-1, 1] == .005
    assert economic_signals(-identity, -raw_breadth, ret)[0]["EB_ID_BREADTH"].iloc[-4, 0] == -.8


def test_breadth_research_rejects_holdout_before_transformations():
    from research.member.economic_bridge import economic_signals
    from src.config import HoldoutViolation

    frame = pd.DataFrame({"A": [1.]}, index=pd.to_datetime(["2022-01-04"]))
    with pytest.raises(HoldoutViolation):
        economic_signals(frame, frame, frame)


def test_cta_stability_layers_enforce_asymmetry_caps_buffer_and_holdout():
    from research.member.ts_cta_stability import (
        apply_deadband_buffer,
        apply_risk_caps_row,
        build_descriptive_weights,
        compute_signal_layers,
    )
    from src.config import HoldoutViolation

    oos_frame = pd.DataFrame({"A": [1.0]}, index=pd.to_datetime(["2022-01-04"]))
    with pytest.raises(HoldoutViolation):
        compute_signal_layers(oos_frame, oos_frame, oos_frame, oos_frame, oos_frame, oos_frame)

    dates = pd.bdate_range("2018-01-02", periods=30)
    cols = ["CU", "AL", "RB", "HC", "AU"]
    base = pd.DataFrame(0.0, index=dates, columns=cols)
    ret1 = base.copy()
    ret1.iloc[0::2] = 0.01
    ret1.iloc[1::2] = -0.01

    raw_id = pd.DataFrame({"CU": 0.2, "AL": -0.2, "RB": 0.2, "HC": -0.2, "AU": 0.2}, index=dates)
    ts_id = pd.DataFrame({"CU": 0.4, "AL": 0.4, "RB": -0.8, "HC": -0.4, "AU": 0.4}, index=dates)
    ts_acc = pd.DataFrame({"CU": 0.8, "AL": 0.8, "RB": 0.8, "HC": -0.8, "AU": 0.8}, index=dates)
    ts_brd = pd.DataFrame({"CU": 0.6, "AL": 0.6, "RB": 0.6, "HC": -0.6, "AU": -0.6}, index=dates)
    roll_y = pd.DataFrame({"CU": 0.1, "AL": 0.1, "RB": 0.1, "HC": 0.1, "AU": 0.1}, index=dates)

    layers, common, vol = compute_signal_layers(raw_id, ts_id, ts_acc, ts_brd, roll_y, ret1)
    assert not common.iloc[:19].any().any()
    last = common.index[-1]
    assert layers["L1_FLOW_PULSE"].loc[last, "AU"] == 0.0
    assert layers["L1_FLOW_PULSE"].loc[last, "CU"] == pytest.approx(0.7)
    assert layers["L2_ASYM_ID_GATE"].loc[last, "CU"] == pytest.approx(0.7)
    assert layers["L2_ASYM_ID_GATE"].loc[last, "AL"] == pytest.approx(0.35)
    assert layers["L2_ASYM_ID_GATE"].loc[last, "RB"] == 0.0
    assert layers["L2_ASYM_ID_GATE"].loc[last, "HC"] == pytest.approx(-0.7)
    assert layers["L3_CARRY_REGIME"].loc[last, "HC"] == pytest.approx(-0.35)
    assert layers["L3_CARRY_REGIME"].loc[last, "CU"] == pytest.approx(0.7)

    # Risk cap invariants: symbol <= 0.15, sector <= 0.35, |net| <= 0.35, gross <= 1.0
    sectors = ["base_metals", "base_metals", "ferrous", "ferrous", "precious_metals"]
    capped = apply_risk_caps_row(np.array([0.4, 0.3, 0.1, -0.05, 0.15]), sectors)
    assert np.max(np.abs(capped)) <= 0.15 + 1e-12
    assert np.sum(np.abs(capped[:2])) <= 0.35 + 1e-12
    assert abs(np.sum(capped)) <= 0.35 + 1e-12
    assert np.sum(np.abs(capped)) <= 1.0 + 1e-12

    # Deadband keeps tiny jitters frozen and exits cleanly
    w_df = pd.DataFrame({"CU": [0.20, 0.22, 0.00], "AL": [-0.20, -0.22, 0.00]}, index=dates[:3])
    buf = apply_deadband_buffer(w_df, rel_tol=0.25)
    assert buf.iloc[1, 0] == pytest.approx(0.20)
    assert buf.iloc[2, 0] == 0.0

    weights = build_descriptive_weights(layers, vol, {c: s for c, s in zip(cols, sectors)})
    assert len(weights) == 6
