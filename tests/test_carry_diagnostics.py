"""Carry diagnostics use synthetic cache records only."""
import pandas as pd

from research.member import carry


def test_load_carry_does_not_fill_missing_symbol_dates(tmp_path, monkeypatch):
    root = tmp_path / "research" / "daily"
    directory = root / "roll_yield"
    directory.mkdir(parents=True)
    dates = pd.to_datetime(["2011-01-03", "2011-01-05"])
    frame = pd.DataFrame(
        {"annualized_yield": [0.12, -0.08]},
        index=pd.MultiIndex.from_arrays(
            [["A", "A"], dates], names=["underlying_symbol", "date"]
        ),
    )
    frame.to_pickle(directory / "A_main_sub.pkl")
    monkeypatch.setattr(
        carry.C, "daily_dir", lambda partition: tmp_path / partition / "daily"
    )

    out = carry.load_carry(pd.date_range("2011-01-03", periods=3), ["A"], "research")

    assert out.A.iloc[0] == 0.12
    assert pd.isna(out.A.iloc[1])
    assert out.A.iloc[2] == -0.08


def test_member_signal_ic_controls_for_carry():
    names = list("ABCDEFGHI")
    values = pd.DataFrame([range(len(names))], columns=names)
    raw, residual = carry.member_signal_ics(values, values, values)

    assert raw.iloc[0] == 1
    assert pd.isna(residual.iloc[0])
