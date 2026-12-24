"""Tests for option_chain.py. Run from the repository root with: python3 -m pytest"""

import os

import numpy as np
import pandas as pd
import pytest

from black_scholes import implied_volatility
from option_chain import (
    CHAIN_FILE,
    DATA_DIR,
    QUOTE_DATE,
    clean_option_chain,
    implied_forward,
    load_option_chain,
)

EXPECTED_COLUMNS = [
    "expiry", "last", "net_change", "bid", "ask", "volume", "vendor_iv", "vendor_delta",
    "vendor_gamma", "open_interest", "strike", "option_type", "spot", "days_to_expiry", "T", "mid",
]


@pytest.fixture(scope="module")
def chain():
    return load_option_chain()


@pytest.fixture(scope="module")
def cleaned(chain):
    return clean_option_chain(chain)


def test_constants():
    assert os.path.isabs(DATA_DIR)
    assert CHAIN_FILE == os.path.join(DATA_DIR, "spx_option_chain_2025-01-29.csv")
    assert os.path.exists(CHAIN_FILE)
    assert QUOTE_DATE == pd.Timestamp("2025-01-29")


def test_load_shape_and_columns(chain):
    assert chain.shape == (24858, 16)
    assert list(chain.columns) == EXPECTED_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(chain["expiry"])


def test_load_works_from_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(load_option_chain()) == 24858


def test_load_accepts_an_explicit_path(chain):
    assert load_option_chain(CHAIN_FILE).equals(chain)


def test_load_contents(chain):
    assert sorted(chain["option_type"].unique()) == ["call", "put"]
    assert (chain["option_type"] == "call").sum() == 12429
    assert (chain["option_type"] == "put").sum() == 12429
    assert chain["expiry"].nunique() == 56
    assert chain["expiry"].min() == pd.Timestamp("2025-01-29")
    assert chain["expiry"].max() == pd.Timestamp("2030-12-20")
    assert chain["strike"].min() == 200
    assert chain["strike"].max() == 12000
    assert chain["spot"].nunique() == 1
    assert chain["spot"].iloc[0] == pytest.approx(6039.3101)


def test_derived_columns(chain):
    assert (chain["days_to_expiry"] == (chain["expiry"] - QUOTE_DATE).dt.days).all()
    assert chain["T"].to_numpy() == pytest.approx((chain["days_to_expiry"] / 365).to_numpy())
    assert chain["mid"].to_numpy() == pytest.approx(((chain["bid"] + chain["ask"]) / 2).to_numpy(), nan_ok=True)
    assert (chain["days_to_expiry"] == 0).sum() == 408
    february = chain[chain["expiry"] == "2025-02-28"]
    assert (february["days_to_expiry"] == 30).all()


def test_quote_date_argument(chain):
    later = load_option_chain(quote_date="2025-01-30")
    assert (later["days_to_expiry"] == chain["days_to_expiry"] - 1).all()


def test_duplicated_keys_in_the_raw_file(chain):
    key = ["expiry", "strike", "option_type"]
    duplicated = chain[chain.duplicated(key, keep=False)]
    assert len(duplicated) == 6748
    assert sorted(duplicated["expiry"].dt.strftime("%Y-%m-%d").unique()) == [
        "2025-02-21", "2025-03-21", "2025-04-17", "2025-05-16", "2025-06-20",
    ]


def test_clean_row_counts_at_each_filter(chain, cleaned):
    key = ["expiry", "strike", "option_type"]
    step_1 = chain[~chain.duplicated(key, keep=False)]
    step_2 = step_1[step_1["days_to_expiry"] >= 7]
    assert len(step_1) == 18110
    assert len(step_2) == 15684
    assert len(cleaned) == 14900
    assert cleaned["expiry"].nunique() == 51
    assert len(chain) == 24858           # the input is not changed


def test_cleaning_keeps_the_once_listed_rows_of_the_merged_expiries(chain, cleaned):
    # Filter (a) drops duplicated rows, not whole expiries: a few strikes of the
    # five merged expiries were listed once and stay in the clean chain. The five
    # expiries that disappear altogether are the ones with fewer than 7 days to run.
    key = ["expiry", "strike", "option_type"]
    merged_expiries = chain.loc[chain.duplicated(key, keep=False), "expiry"].unique()
    step_1 = chain[~chain.duplicated(key, keep=False)]
    assert step_1["expiry"].nunique() == 56
    leftovers = cleaned[cleaned["expiry"].isin(merged_expiries)]
    assert len(leftovers) == 118
    assert leftovers["expiry"].nunique() == 5
    assert cleaned[~cleaned["expiry"].isin(merged_expiries)]["expiry"].nunique() == 46
    gone = sorted(set(chain["expiry"].dt.strftime("%Y-%m-%d")) - set(cleaned["expiry"].dt.strftime("%Y-%m-%d")))
    assert gone == ["2025-01-29", "2025-01-30", "2025-01-31", "2025-02-03", "2025-02-04"]


def test_clean_result_is_tidy(cleaned):
    key = ["expiry", "strike", "option_type"]
    assert list(cleaned.columns) == EXPECTED_COLUMNS
    assert not cleaned.duplicated(key).any()
    assert (cleaned["days_to_expiry"] >= 7).all()
    assert (cleaned["bid"] >= 0.5).all()
    assert (cleaned["ask"] > cleaned["bid"]).all()
    assert list(cleaned.index) == list(range(len(cleaned)))
    assert cleaned.equals(cleaned.sort_values(key).reset_index(drop=True))


def test_clean_arguments(chain):
    strict = clean_option_chain(chain, min_days=30, min_bid=5.0)
    assert (strict["days_to_expiry"] >= 30).all()
    assert (strict["bid"] >= 5.0).all()
    assert len(strict) < 14900


def test_implied_forward_on_exact_parity_prices():
    strikes = np.array([90.0, 100.0, 110.0, 120.0])
    forward, discount_factor = 105.0, 0.97
    difference = discount_factor * (forward - strikes)
    put_prices = np.array([1.0, 3.0, 7.0, 13.0])
    result = implied_forward(strikes, put_prices + difference, put_prices)
    assert result == pytest.approx((forward, discount_factor), rel=1e-10)
    assert isinstance(result[0], float) and isinstance(result[1], float)


def test_implied_forward_rejects_bad_input():
    with pytest.raises(ValueError, match="two or more strikes"):
        implied_forward([100.0], [5.0], [4.0])
    with pytest.raises(ValueError, match="fall as the strike rises"):
        implied_forward([90.0, 100.0, 110.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="same length"):
        implied_forward([90.0, 100.0], [1.0, 2.0, 3.0], [3.0, 2.0])


def call_put_pairs(cleaned, expiry, spot):
    """Mid prices of calls and puts at the strikes within 10% of the spot that have both."""
    one_expiry = cleaned[cleaned["expiry"] == expiry]
    pairs = one_expiry.pivot(index="strike", columns="option_type", values="mid").dropna()
    return pairs[(pairs.index >= 0.9 * spot) & (pairs.index <= 1.1 * spot)]


@pytest.mark.parametrize(
    "expiry, days, n_pairs, forward, discount_factor, implied_rate, residual",
    [
        ("2025-02-28", 30, 219, 6078.68, 0.99619, 0.0465, 0.362),
        ("2025-03-31", 61, 233, 6096.76, 0.99257, 0.0446, 0.367),
        ("2025-06-30", 152, 186, 6154.49, 0.98179, 0.0441, 0.401),
        ("2025-12-31", 336, 48, 6266.90, 0.96041, 0.0439, 0.439),
    ],
)
def test_forward_from_the_committed_chain(cleaned, expiry, days, n_pairs, forward, discount_factor,
                                          implied_rate, residual):
    spot = cleaned["spot"].iloc[0]
    pairs = call_put_pairs(cleaned, expiry, spot)
    assert len(pairs) == n_pairs
    fitted_forward, fitted_discount_factor = implied_forward(pairs.index, pairs["call"], pairs["put"])
    assert fitted_forward == pytest.approx(forward, abs=0.01)
    assert fitted_discount_factor == pytest.approx(discount_factor, abs=1e-5)
    assert -np.log(fitted_discount_factor) / (days / 365) == pytest.approx(implied_rate, abs=1e-4)
    parity_residual = pairs["call"] - pairs["put"] - fitted_discount_factor * (fitted_forward - pairs.index)
    assert parity_residual.abs().max() == pytest.approx(residual, abs=1e-3)


def test_implied_volatility_from_the_chain_agrees_between_call_and_put(cleaned):
    # The 6040 strike, 28 February 2025 expiry. With the forward from parity,
    # the call and the put imply almost the same volatility (0.1303 and 0.1305).
    spot = cleaned["spot"].iloc[0]
    expiry, strike, T = "2025-02-28", 6040, 30 / 365
    pairs = call_put_pairs(cleaned, expiry, spot)
    forward, discount_factor = implied_forward(pairs.index, pairs["call"], pairs["put"])
    rate = -np.log(discount_factor) / T
    adjusted_spot = discount_factor * forward
    assert adjusted_spot == pytest.approx(6055.50, abs=0.01)
    call_vol = implied_volatility(pairs.loc[strike, "call"], adjusted_spot, strike, T, rate, "call")
    put_vol = implied_volatility(pairs.loc[strike, "put"], adjusted_spot, strike, T, rate, "put")
    assert call_vol == pytest.approx(0.1303, abs=5e-5)
    assert put_vol == pytest.approx(0.1305, abs=5e-5)
    # The trap: using the file's spot and no dividends, call and put disagree.
    trap_call = implied_volatility(pairs.loc[strike, "call"], spot, strike, T, rate, "call")
    trap_put = implied_volatility(pairs.loc[strike, "put"], spot, strike, T, rate, "put")
    assert trap_call == pytest.approx(0.1436, abs=5e-5)
    assert trap_put == pytest.approx(0.1202, abs=5e-5)
