"""Tests for black_scholes.py. Run from the repository root with: python3 -m pytest"""

import numpy as np
import pytest

from black_scholes import (
    black_scholes,
    black_scholes_call,
    black_scholes_d1_d2,
    black_scholes_greeks,
    black_scholes_put,
    black_scholes_vega,
    implied_volatility,
)

# The week's standard example.
S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.20


def test_d1_and_d2_of_the_standard_example():
    d1, d2 = black_scholes_d1_d2(S0, K, T, r, sigma)
    assert d1 == pytest.approx(0.35, abs=1e-12)
    assert d2 == pytest.approx(0.15, abs=1e-12)


def test_call_price_and_delta():
    price, delta = black_scholes_call(S0, K, T, r, sigma)
    assert price == pytest.approx(10.450584, abs=1e-6)
    assert delta == pytest.approx(0.636831, abs=1e-6)


def test_put_price_and_delta():
    price, delta = black_scholes_put(S0, K, T, r, sigma)
    assert price == pytest.approx(5.573526, abs=1e-6)
    assert delta == pytest.approx(-0.363169, abs=1e-6)


def test_put_call_parity():
    call_price, _ = black_scholes_call(S0, K, T, r, sigma)
    put_price, _ = black_scholes_put(S0, K, T, r, sigma)
    assert call_price - put_price == pytest.approx(4.877058, abs=1e-6)
    assert call_price - put_price == pytest.approx(S0 - K * np.exp(-r * T), abs=1e-12)


def test_scalar_results_behave_as_floats():
    price, delta = black_scholes_call(S0, K, T, r, sigma)
    assert isinstance(price, float)
    assert isinstance(delta, float)
    assert isinstance(black_scholes(S0, K, T, r, sigma, "put"), float)
    assert isinstance(black_scholes_vega(S0, K, T, r, sigma), float)


def test_week_1_examples_still_work():
    # Week 1 called the function with keywords S, K, T, r, sigma.
    price, delta = black_scholes_call(S=100, K=95, T=1, r=0.05, sigma=0.20)
    assert price == pytest.approx(13.346465, abs=1e-6)
    assert delta == pytest.approx(0.727897, abs=1e-6)
    price, delta = black_scholes_put(S=100, K=95, T=1, r=0.05, sigma=0.20)
    assert price == pytest.approx(3.713260, abs=1e-6)
    assert delta == pytest.approx(-0.272103, abs=1e-6)
    price, delta = black_scholes_call(S=200, K=50, T=1, r=0.05, sigma=0.20)
    assert price == pytest.approx(152.438529, abs=1e-6)
    assert delta == pytest.approx(1.0, abs=1e-6)
    price, _ = black_scholes_call(S=50, K=200, T=1, r=0.05, sigma=0.20)
    assert 0 < price < 1e-9


@pytest.mark.parametrize(
    "inputs, call_price, put_price",
    [
        ((45, 50, 1, 0.05, 0.25), 3.434907, 5.996378),
        ((100, 110, 0.25, 0.03, 0.40), 4.529128, 13.707214),
        ((45, 46, 0.25, 0.04, 0.25), 1.995295, 2.537587),
    ],
)
def test_other_parameter_sets(inputs, call_price, put_price):
    assert black_scholes_call(*inputs)[0] == pytest.approx(call_price, abs=1e-6)
    assert black_scholes_put(*inputs)[0] == pytest.approx(put_price, abs=1e-6)


def test_illustrative_bhp_deltas_and_second_put():
    assert black_scholes_call(45, 46, 0.25, 0.04, 0.25)[1] == pytest.approx(0.486705, abs=1e-6)
    price, delta = black_scholes_put(45, 44, 0.25, 0.04, 0.25)
    assert price == pytest.approx(1.561803, abs=1e-6)
    assert delta == pytest.approx(-0.373619, abs=1e-6)


def test_array_of_share_prices():
    prices, deltas = black_scholes_call(np.array([80, 90, 100, 110, 120]), K, T, r, sigma)
    assert prices == pytest.approx([1.8594, 5.0912, 10.4506, 17.6630, 26.1690], abs=5e-5)
    assert deltas == pytest.approx([0.2219, 0.4298, 0.6368, 0.7958, 0.8965], abs=5e-5)


def test_array_of_strikes():
    strikes = np.array([80, 90, 100, 110, 120])
    calls = black_scholes(S0, strikes, T, r, sigma, "call")
    puts = black_scholes(S0, strikes, T, r, sigma, "put")
    assert calls == pytest.approx([24.5888, 16.6994, 10.4506, 6.0401, 3.2475], abs=5e-5)
    assert puts == pytest.approx([0.6872, 2.3101, 5.5735, 10.6753, 17.3950], abs=5e-5)


def test_array_of_volatilities_and_of_times():
    by_sigma = black_scholes_call(S0, K, T, r, np.array([0.1, 0.2, 0.3, 0.4]))[0]
    assert by_sigma == pytest.approx([6.8050, 10.4506, 14.2313, 18.0230], abs=5e-5)
    by_time = black_scholes_call(S0, K, np.array([1, 0.5, 0.25, 1 / 12, 0.01]), r, sigma)[0]
    assert by_time == pytest.approx([10.4506, 6.8887, 4.6150, 2.5121, 0.8229], abs=5e-5)


def test_black_scholes_wrapper_and_option_type_rule():
    assert black_scholes(S0, K, T, r, sigma) == pytest.approx(10.450584, abs=1e-6)
    assert black_scholes(S0, K, T, r, sigma, "Call") == pytest.approx(10.450584, abs=1e-6)
    assert black_scholes(S0, K, T, r, sigma, "put") == pytest.approx(5.573526, abs=1e-6)
    assert black_scholes(S0, K, T, r, sigma, option_type="PUT") == pytest.approx(5.573526, abs=1e-6)
    with pytest.raises(ValueError, match='option_type must be "call" or "put"'):
        black_scholes(S0, K, T, r, sigma, "c")
    with pytest.raises(ValueError):
        black_scholes(S0, K, T, r, sigma, None)


@pytest.mark.parametrize(
    "inputs, name",
    [
        ((100, 100, 0, 0.05, 0.20), "T"),
        ((100, 100, 1, 0.05, 0), "sigma"),
        ((-1, 100, 1, 0.05, 0.20), "S"),
        ((100, 0, 1, 0.05, 0.20), "K"),
    ],
)
def test_non_positive_inputs_raise(inputs, name):
    for function in (black_scholes_call, black_scholes_put, black_scholes, black_scholes_vega,
                     black_scholes_d1_d2, black_scholes_greeks):
        with pytest.raises(ValueError, match=f"{name} must be positive"):
            function(*inputs)


def test_one_bad_element_in_an_array_raises():
    with pytest.raises(ValueError, match="S must be positive"):
        black_scholes_call(np.array([100, 0, 120]), K, T, r, sigma)


def test_negative_rate_is_allowed():
    call_price, _ = black_scholes_call(S0, K, T, -0.01, sigma)
    put_price, _ = black_scholes_put(S0, K, T, -0.01, sigma)
    assert call_price - put_price == pytest.approx(S0 - K * np.exp(0.01), abs=1e-12)


def test_vega():
    vega = black_scholes_vega(S0, K, T, r, sigma)
    assert vega == pytest.approx(37.524035, abs=1e-6)
    repriced = black_scholes_call(S0, K, T, r, 0.21)[0] - black_scholes_call(S0, K, T, r, 0.20)[0]
    assert repriced == pytest.approx(0.375704, abs=1e-6)


def test_delta_matches_bump_and_reprice():
    bump = 0.01
    up = black_scholes_call(S0 + bump, K, T, r, sigma)[0]
    down = black_scholes_call(S0 - bump, K, T, r, sigma)[0]
    assert (up - down) / (2 * bump) == pytest.approx(black_scholes_call(S0, K, T, r, sigma)[1], abs=1e-6)


def test_greeks_of_the_call():
    greeks = black_scholes_greeks(S0, K, T, r, sigma, "call")
    assert set(greeks) == {"delta", "gamma", "vega", "theta", "rho"}
    assert greeks["delta"] == pytest.approx(0.636831, abs=1e-6)
    assert greeks["gamma"] == pytest.approx(0.018762, abs=1e-6)
    assert greeks["vega"] == pytest.approx(37.524035, abs=1e-6)
    assert greeks["theta"] == pytest.approx(-6.414028, abs=1e-6)
    assert greeks["rho"] == pytest.approx(53.232482, abs=1e-6)
    assert greeks["theta"] / 365 == pytest.approx(-0.017573, abs=1e-6)


def test_greeks_of_the_put():
    greeks = black_scholes_greeks(S0, K, T, r, sigma, "put")
    assert greeks["delta"] == pytest.approx(-0.363169, abs=1e-6)
    assert greeks["gamma"] == pytest.approx(0.018762, abs=1e-6)
    assert greeks["vega"] == pytest.approx(37.524035, abs=1e-6)
    assert greeks["theta"] == pytest.approx(-1.657880, abs=1e-6)
    assert greeks["rho"] == pytest.approx(-41.890461, abs=1e-6)
    with pytest.raises(ValueError):
        black_scholes_greeks(S0, K, T, r, sigma, "c")


def test_greeks_match_bump_and_reprice():
    greeks = black_scholes_greeks(S0, K, T, r, sigma, "put")
    bump = 1e-4
    rho = (black_scholes(S0, K, T, r + bump, sigma, "put")
           - black_scholes(S0, K, T, r - bump, sigma, "put")) / (2 * bump)
    theta = -(black_scholes(S0, K, T + bump, r, sigma, "put")
              - black_scholes(S0, K, T - bump, r, sigma, "put")) / (2 * bump)
    gamma = (black_scholes(S0 + 0.01, K, T, r, sigma, "put") - 2 * black_scholes(S0, K, T, r, sigma, "put")
             + black_scholes(S0 - 0.01, K, T, r, sigma, "put")) / 0.01 ** 2
    assert rho == pytest.approx(greeks["rho"], abs=1e-5)
    assert theta == pytest.approx(greeks["theta"], abs=1e-5)
    assert gamma == pytest.approx(greeks["gamma"], abs=1e-5)


def test_implied_volatility_recovers_the_input():
    assert implied_volatility(10.450584, S0, K, T, r) == pytest.approx(0.2, abs=1e-6)
    assert implied_volatility(5.573526, S0, K, T, r, "put") == pytest.approx(0.2, abs=1e-6)
    assert implied_volatility(5.573526, S0, K, T, r, option_type="Put") == pytest.approx(0.2, abs=1e-6)


def test_implied_volatility_reference_values():
    assert implied_volatility(12.00, S0, K, T, r) == pytest.approx(0.241117, abs=1e-6)
    assert implied_volatility(8.00, S0, K, T, r) == pytest.approx(0.133776, abs=1e-6)
    assert implied_volatility(2.20, 45, 46, 0.25, 0.04) == pytest.approx(0.272813, abs=1e-6)
    assert isinstance(implied_volatility(12.00, S0, K, T, r), float)


def test_implied_volatility_rejects_prices_outside_the_range():
    with pytest.raises(ValueError, match="4.8771"):
        implied_volatility(4.00, S0, K, T, r)
    with pytest.raises(ValueError, match="no-arbitrage range"):
        implied_volatility(101.00, S0, K, T, r)
    with pytest.raises(ValueError):
        implied_volatility(96.00, S0, K, T, r, "put")      # above K * exp(-r * T) = 95.12
    with pytest.raises(ValueError):
        implied_volatility(10.45, S0, K, T, r, "c")


def test_implied_volatility_outside_the_search_range():
    with pytest.raises(ValueError, match="search range"):
        implied_volatility(10.450584, S0, K, T, r, high=0.1)
    with pytest.raises(ValueError, match="search range"):
        implied_volatility(10.450584, S0, K, T, r, low=0.3)
