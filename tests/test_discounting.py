"""Tests for discounting.py. Run from the repository root with: python3 -m pytest

The tests at the top need nothing but this repository (the flat-rate path).
The tests in the second half need the week 3 curve package (fm-yield-curve);
they are skipped, not failed, when it is not installed.
"""

import os

import numpy as np
import pandas as pd
import pytest

import discounting
from black_scholes import black_scholes_call, black_scholes_put
from discounting import (
    CURVE_AVAILABLE,
    CURVE_FILE,
    DATA_DIR,
    INSTALL_COMMAND,
    curve_discount_factor,
    curve_zero_rate,
    flat_zero_curve,
    load_zero_curve,
)
from monte_carlo import monte_carlo_estimate, simulate_terminal_prices

needs_curve = pytest.mark.skipif(
    not CURVE_AVAILABLE, reason="the week 3 curve package (fm-yield-curve) is not installed"
)

# ---------------------------------------------------------------------------
# Flat-rate path: runs with or without the week 3 package
# ---------------------------------------------------------------------------


def test_constants():
    assert isinstance(CURVE_AVAILABLE, bool)
    assert os.path.isabs(DATA_DIR)
    assert CURVE_FILE == os.path.join(DATA_DIR, "zero_curve_2026-12-16.csv")
    assert os.path.exists(CURVE_FILE)
    assert INSTALL_COMMAND.startswith("pip install ")
    assert "FM_yield_curve@v1.0.0" in INSTALL_COMMAND


def test_curve_file_is_the_week_3_curve():
    nodes = pd.read_csv(CURVE_FILE)
    assert list(nodes.columns) == ["maturity_years", "zero_rate", "discount_factor"]
    assert len(nodes) == 11
    assert nodes["maturity_years"].iloc[0] == 0.25
    assert nodes["maturity_years"].iloc[-1] == 5.0
    assert nodes["maturity_years"].is_monotonic_increasing
    # The two columns of the file agree with each other: DF = exp(-zero_rate * maturity).
    implied = np.exp(-nodes["zero_rate"] * nodes["maturity_years"])
    assert implied.to_numpy() == pytest.approx(nodes["discount_factor"].to_numpy(), abs=1e-6)


def test_flat_rate_discount_factor():
    assert curve_discount_factor(1, flat_rate=0.05) == pytest.approx(0.95122942, abs=1e-8)
    assert curve_discount_factor(1, flat_rate=0.049) == pytest.approx(0.95218113, abs=1e-8)
    assert curve_discount_factor(0, flat_rate=0.05) == 1.0
    assert curve_discount_factor(30, flat_rate=0.05) == pytest.approx(np.exp(-1.5))
    assert isinstance(curve_discount_factor(1, flat_rate=0.05), float)


def test_flat_rate_zero_rate():
    for T in (0.1, 1, 7.5):
        assert curve_zero_rate(T, flat_rate=0.049) == pytest.approx(0.049, abs=1e-12)
    assert isinstance(curve_zero_rate(1, flat_rate=0.049), float)


def test_flat_path_errors():
    with pytest.raises(ValueError, match="curve or a flat_rate"):
        curve_discount_factor(1)
    with pytest.raises(ValueError, match="must not be negative"):
        curve_discount_factor(-0.5, flat_rate=0.05)
    with pytest.raises(ValueError, match="T must be positive"):
        curve_zero_rate(0, flat_rate=0.05)
    with pytest.raises(ValueError, match="T must be positive"):
        curve_zero_rate(-1, flat_rate=0.05)


def test_fallback_prices_with_the_flat_rate():
    # What notebook 7 shows when the week 3 package is absent: FLAT_RATE = 0.049 everywhere.
    flat_rate = 0.049
    expected = {0.25: (4.6019, 3.3844), 1: (10.3974, 5.6155), 5: (28.8930, 7.1634)}
    for T, (call_price, put_price) in expected.items():
        rate = curve_zero_rate(T, None, flat_rate)
        assert black_scholes_call(100, 100, T, rate, 0.2)[0] == pytest.approx(call_price, abs=5e-5)
        assert black_scholes_put(100, 100, T, rate, 0.2)[0] == pytest.approx(put_price, abs=5e-5)


def test_without_the_package_the_loaders_explain_what_to_do(monkeypatch):
    # Pretend the guarded import failed, whatever is installed.
    monkeypatch.setattr(discounting, "CURVE_AVAILABLE", False)
    with pytest.raises(ImportError, match="fm-yield-curve") as error:
        discounting.load_zero_curve()
    assert INSTALL_COMMAND in str(error.value)
    with pytest.raises(ImportError, match="not installed"):
        discounting.flat_zero_curve(0.05)
    # The flat-rate functions do not need the package.
    assert discounting.curve_discount_factor(1, flat_rate=0.05) == pytest.approx(0.95122942, abs=1e-8)


# ---------------------------------------------------------------------------
# Curve path: needs the week 3 package
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def curve():
    pytest.importorskip("curve_classes_and_functions")
    return load_zero_curve()


REFERENCE = [
    # T, discount factor, zero rate
    (0.1, 0.99510229, 0.049097),
    (0.25, 0.98780066, 0.049097),
    (0.5, 0.97456388, 0.051530),
    (0.75, 0.96328703, 0.049872),
    (1, 0.95214066, 0.049042),
    (1.5, 0.93256415, 0.046545),
    (2, 0.91572329, 0.044021),
    (2.5, 0.89730296, 0.043345),
    (3, 0.87990590, 0.042647),
    (4, 0.84279558, 0.042758),
    (5, 0.80712950, 0.042854),
]


@needs_curve
@pytest.mark.parametrize("T, discount_factor, zero_rate", REFERENCE)
def test_curve_reference_values(curve, T, discount_factor, zero_rate):
    assert curve_discount_factor(T, curve) == pytest.approx(discount_factor, abs=1e-7)
    assert curve_zero_rate(T, curve) == pytest.approx(zero_rate, abs=1e-6)


@needs_curve
def test_curve_agrees_with_the_discount_factor_column_of_the_file(curve):
    nodes = pd.read_csv(CURVE_FILE)
    for maturity, expected in zip(nodes["maturity_years"], nodes["discount_factor"]):
        assert curve_discount_factor(float(maturity), curve) == pytest.approx(expected, abs=1e-6)


@needs_curve
def test_curve_has_the_eleven_nodes_of_the_file(curve):
    positive_nodes = [maturity for maturity in curve.maturities if maturity > 0]
    assert positive_nodes == pytest.approx(
        [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])


@needs_curve
def test_load_works_from_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert curve_discount_factor(1, load_zero_curve()) == pytest.approx(0.95214066, abs=1e-7)
    assert curve_discount_factor(1, load_zero_curve(CURVE_FILE)) == pytest.approx(0.95214066, abs=1e-7)


@needs_curve
def test_curve_edge_rules(curve):
    # At time 0 a dollar is worth a dollar.
    assert curve_discount_factor(0, curve) == 1.0
    # Before the first node the zero rate is flat at the first node's rate.
    assert curve_discount_factor(0.1, curve) == pytest.approx(np.exp(-0.04909744 * 0.1), abs=1e-12)
    assert curve_zero_rate(0.01, curve) == pytest.approx(0.04909744, abs=1e-10)
    # Beyond the last node: an error, not a guess.
    with pytest.raises(ValueError, match="beyond the last curve node"):
        curve_discount_factor(6, curve)
    with pytest.raises(ValueError, match="beyond the last curve node"):
        curve_zero_rate(5.01, curve)
    with pytest.raises(ValueError, match="must not be negative"):
        curve_discount_factor(-1, curve)
    with pytest.raises(ValueError, match="T must be positive"):
        curve_zero_rate(0, curve)


@needs_curve
def test_a_given_curve_takes_priority_over_flat_rate(curve):
    assert curve_discount_factor(1, curve, flat_rate=0.20) == pytest.approx(0.95214066, abs=1e-7)


@needs_curve
def test_discount_factors_fall_with_maturity(curve):
    grid = np.linspace(0, 5, 101)
    factors = [curve_discount_factor(float(T), curve) for T in grid]
    assert all(later < earlier for earlier, later in zip(factors, factors[1:]))


@needs_curve
def test_flat_zero_curve_matches_the_flat_rate_path():
    flat_curve = flat_zero_curve(0.05)
    assert curve_discount_factor(1, flat_curve) == pytest.approx(0.95122942, abs=1e-8)
    for T in (0.25, 1, 10, 30):
        assert curve_discount_factor(T, flat_curve) == pytest.approx(
            curve_discount_factor(T, flat_rate=0.05), abs=1e-12)
    with pytest.raises(ValueError):
        curve_discount_factor(31, flat_curve)
    assert curve_discount_factor(8, flat_zero_curve(0.03, max_maturity=10)) == pytest.approx(np.exp(-0.24))


@needs_curve
@pytest.mark.parametrize(
    "T, call_price, put_price",
    [
        (0.25, 4.6032, 3.3833),
        (0.75, 8.7672, 5.0959),
        (1, 10.3997, 5.6137),
        (2, 15.5001, 7.0724),
        (3, 19.7915, 7.7821),
        (5, 27.3934, 8.1064),
    ],
)
def test_black_scholes_with_curve_rates(curve, T, call_price, put_price):
    rate = curve_zero_rate(T, curve)
    call = black_scholes_call(100, 100, T, rate, 0.2)[0]
    put = black_scholes_put(100, 100, T, rate, 0.2)[0]
    assert call == pytest.approx(call_price, abs=5e-5)
    assert put == pytest.approx(put_price, abs=5e-5)
    # Put-call parity with the curve's discount factor.
    assert call - put == pytest.approx(100 - 100 * curve_discount_factor(T, curve), abs=1e-10)


@needs_curve
def test_monthly_forward_rates_over_the_first_year(curve):
    months = np.arange(13) / 12
    factors = [curve_discount_factor(float(T), curve) for T in months]
    forwards = [-np.log(factors[i + 1] / factors[i]) * 12 for i in range(12)]
    assert forwards[:3] == pytest.approx([0.049097] * 3, abs=1e-6)
    assert forwards[3:6] == pytest.approx([0.053963] * 3, abs=1e-6)
    assert forwards[6:] == pytest.approx([0.046555] * 6, abs=1e-6)


@needs_curve
def test_monte_carlo_with_the_curve(curve):
    rate = curve_zero_rate(1, curve)
    rng = np.random.default_rng(42)
    S_T = simulate_terminal_prices(100, rate, 0.2, 1, 100_000, rng)
    price, standard_error = monte_carlo_estimate(np.maximum(S_T - 100, 0), curve_discount_factor(1, curve))
    exact = black_scholes_call(100, 100, 1, rate, 0.2)[0]
    assert exact == pytest.approx(10.3997, abs=5e-5)
    assert abs(price - exact) < 3 * standard_error
    assert price == pytest.approx(10.3698, abs=1e-3)       # seed 42 reference, loose
    assert standard_error == pytest.approx(0.0467, abs=1e-3)


@needs_curve
def test_option_market_curve_from_discount_factors():
    # Notebook 7 section 6: discount factors from put-call parity loaded into the same class.
    from curve_classes_and_functions import ZeroCurve

    market_curve = ZeroCurve()
    for days, factor in ((30, 0.99619), (61, 0.99257), (152, 0.98179), (336, 0.96041)):
        market_curve.add_discount_factor(days / 365, factor)
    for days, factor in ((30, 0.99619), (61, 0.99257), (152, 0.98179), (336, 0.96041)):
        assert curve_discount_factor(days / 365, market_curve) == pytest.approx(factor, abs=1e-9)
    assert curve_zero_rate(61 / 365, market_curve) == pytest.approx(0.0446, abs=1e-4)
    assert curve_zero_rate(336 / 365, market_curve) == pytest.approx(0.0439, abs=1e-4)
