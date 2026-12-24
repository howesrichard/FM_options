"""Tests for monte_carlo.py. Run from the repository root with: python3 -m pytest

Monte Carlo prices are random, so they are never compared with a reference to
more decimals than the standard error allows. Exact identities (shapes, the
same seed giving the same numbers, the closed form) are tested tightly.
"""

import numpy as np
import pytest

from black_scholes import black_scholes_call, black_scholes_put
from monte_carlo import (
    geometric_asian_call,
    monte_carlo_asian_call,
    monte_carlo_estimate,
    monte_carlo_european,
    simulate_gbm_paths,
    simulate_terminal_prices,
)

# The week's standard example.
S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.20
BLACK_SCHOLES_CALL = 10.450584
BLACK_SCHOLES_PUT = 5.573526


def test_terminal_prices_shape_and_statistics():
    rng = np.random.default_rng(42)
    S_T = simulate_terminal_prices(100, 0.10, 0.2, 1, 100_000, rng)
    assert S_T.shape == (100_000,)
    assert np.all(S_T > 0)
    log_returns = np.log(S_T / 100)
    # Theory: mean of S_T is 100 * exp(0.10) = 110.5171; median 108.3287;
    # log return has mean 0.10 - 0.02 = 0.08 and standard deviation 0.20.
    assert S_T.mean() == pytest.approx(110.5171, abs=0.25)
    assert np.median(S_T) == pytest.approx(108.3287, abs=0.35)
    assert log_returns.mean() == pytest.approx(0.08, abs=0.003)
    assert log_returns.std(ddof=1) == pytest.approx(0.20, abs=0.003)
    assert (S_T > 100).mean() == pytest.approx(0.655422, abs=0.006)


def test_terminal_prices_reference_numbers_for_seed_42():
    # These depend on the NumPy random stream, so the tolerance is loose.
    rng = np.random.default_rng(42)
    S_T = simulate_terminal_prices(100, 0.10, 0.2, 1, 100_000, rng)
    assert S_T.mean() == pytest.approx(110.4411, abs=1e-3)
    assert np.median(S_T) == pytest.approx(108.1338, abs=1e-3)


def test_same_seed_gives_the_same_numbers():
    first = simulate_terminal_prices(S0, r, sigma, T, 1000, np.random.default_rng(7))
    second = simulate_terminal_prices(S0, r, sigma, T, 1000, np.random.default_rng(7))
    third = simulate_terminal_prices(S0, r, sigma, T, 1000, np.random.default_rng(8))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)


def test_gbm_paths_shapes_and_first_row():
    rng = np.random.default_rng(42)
    times, paths = simulate_gbm_paths(100, 0.08, 0.2, 1, 252, 20, rng)
    assert times.shape == (253,)
    assert times[0] == 0 and times[-1] == pytest.approx(1.0)
    assert paths.shape == (253, 20)
    assert np.all(paths[0] == 100)       # row 0 is S0 for every path
    assert np.all(paths > 0)


def test_gbm_paths_draw_order_matches_the_specification():
    # One draw of shape (n_steps, n_paths), then a cumulative sum down each column.
    n_steps, n_paths, mu = 12, 5, 0.08
    _, paths = simulate_gbm_paths(S0, mu, sigma, T, n_steps, n_paths, np.random.default_rng(3))
    z = np.random.default_rng(3).standard_normal((n_steps, n_paths))
    dt = T / n_steps
    expected = np.empty((n_steps + 1, n_paths))
    expected[0] = S0
    for step in range(n_steps):
        expected[step + 1] = expected[step] * np.exp((mu - sigma ** 2 / 2) * dt + sigma * np.sqrt(dt) * z[step])
    assert paths == pytest.approx(expected, rel=1e-12)


def test_gbm_single_path_reference_for_seed_42():
    rng = np.random.default_rng(42)
    _, paths = simulate_gbm_paths(100, 0.08, 0.2, 1, 252, 1, rng)
    assert paths[-1, 0] == pytest.approx(91.0674, abs=1e-3)
    assert paths.min() == pytest.approx(86.9873, abs=1e-3)
    assert paths.max() == pytest.approx(108.4842, abs=1e-3)


def test_gbm_final_prices_have_the_right_mean():
    rng = np.random.default_rng(42)
    _, paths = simulate_gbm_paths(100, 0.08, 0.2, 1, 252, 2000, rng)
    # Theory: 100 * exp(0.08) = 108.3287; the standard error of the mean is about 0.49.
    assert paths[-1].mean() == pytest.approx(108.3287, abs=1.5)


def test_gbm_with_one_step_matches_terminal_prices():
    stepped = simulate_gbm_paths(S0, r, sigma, T, 1, 1000, np.random.default_rng(42))[1][-1]
    direct = simulate_terminal_prices(S0, r, sigma, T, 1000, np.random.default_rng(42))
    assert stepped == pytest.approx(direct, rel=1e-12)


def test_rng_must_be_a_generator():
    message = "rng must be a numpy Generator"
    with pytest.raises(TypeError, match=message):
        simulate_terminal_prices(S0, r, sigma, T, 100, 42)
    with pytest.raises(TypeError, match=message):
        simulate_gbm_paths(S0, r, sigma, T, 12, 100, None)
    with pytest.raises(TypeError, match=message):
        monte_carlo_european(S0, K, T, r, sigma, 100, 42)
    with pytest.raises(TypeError, match=message):
        monte_carlo_asian_call(S0, K, T, r, sigma, 12, 100, np.random.RandomState(42))


def test_rng_has_no_default():
    with pytest.raises(TypeError):
        simulate_terminal_prices(S0, r, sigma, T, 100)
    with pytest.raises(TypeError):
        monte_carlo_european(S0, K, T, r, sigma, 100)


@pytest.mark.parametrize(
    "arguments",
    [
        (0, 0.05, 0.2, 1, 100),      # S0
        (100, 0.05, 0, 1, 100),      # sigma
        (100, 0.05, 0.2, 0, 100),    # T
        (100, 0.05, 0.2, 1, 0),      # n_paths
        (100, 0.05, 0.2, 1, 10.5),   # n_paths
    ],
)
def test_terminal_prices_rejects_bad_inputs(arguments):
    with pytest.raises(ValueError):
        simulate_terminal_prices(*arguments, np.random.default_rng(42))


def test_gbm_paths_rejects_bad_inputs():
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError, match="n_steps"):
        simulate_gbm_paths(S0, r, sigma, T, 0, 10, rng)
    with pytest.raises(ValueError, match="n_paths"):
        simulate_gbm_paths(S0, r, sigma, T, 12, 0, rng)
    with pytest.raises(ValueError, match="S0"):
        simulate_gbm_paths(-1, r, sigma, T, 12, 10, rng)
    with pytest.raises(ValueError, match="T"):
        simulate_gbm_paths(S0, r, sigma, -1, 12, 10, rng)


def test_monte_carlo_estimate_by_hand():
    price, standard_error = monte_carlo_estimate([0.0, 10.0, 20.0, 30.0], 0.5)
    assert price == pytest.approx(7.5)
    # Discounted payoffs 0, 5, 10, 15: sample standard deviation 6.454972, divided by 2.
    assert standard_error == pytest.approx(3.227486, abs=1e-6)
    assert isinstance(price, float) and isinstance(standard_error, float)


def test_monte_carlo_estimate_needs_two_payoffs():
    with pytest.raises(ValueError, match="at least 2"):
        monte_carlo_estimate([5.0], 1.0)
    with pytest.raises(ValueError, match="at least 2"):
        monte_carlo_estimate([], 1.0)


def test_european_call_is_within_three_standard_errors():
    rng = np.random.default_rng(42)
    price, standard_error = monte_carlo_european(S0, K, T, r, sigma, 100_000, rng)
    assert abs(price - BLACK_SCHOLES_CALL) < 3 * standard_error
    assert 0.04 < standard_error < 0.055
    assert BLACK_SCHOLES_CALL == pytest.approx(black_scholes_call(S0, K, T, r, sigma)[0], abs=1e-6)


def test_european_call_reference_for_seed_42():
    # Loose tolerance: the value depends on the NumPy random stream.
    rng = np.random.default_rng(42)
    price, standard_error = monte_carlo_european(S0, K, T, r, sigma, 100_000, rng)
    assert price == pytest.approx(10.4205, abs=1e-3)
    assert standard_error == pytest.approx(0.0468, abs=1e-3)


def test_european_put_is_within_three_standard_errors():
    rng = np.random.default_rng(42)
    price, standard_error = monte_carlo_european(S0, K, T, r, sigma, 100_000, rng, option_type="put")
    assert abs(price - BLACK_SCHOLES_PUT) < 3 * standard_error
    assert 0.02 < standard_error < 0.035
    assert BLACK_SCHOLES_PUT == pytest.approx(black_scholes_put(S0, K, T, r, sigma)[0], abs=1e-6)


def test_standard_error_shrinks_with_the_square_root_of_the_paths():
    small = monte_carlo_european(S0, K, T, r, sigma, 10_000, np.random.default_rng(42))[1]
    large = monte_carlo_european(S0, K, T, r, sigma, 1_000_000, np.random.default_rng(42))[1]
    assert small / large == pytest.approx(10, rel=0.05)


def test_reusing_a_generator_gives_a_different_price_each_time():
    rng = np.random.default_rng(42)
    prices = [monte_carlo_european(S0, K, T, r, sigma, 10_000, rng)[0] for _ in range(3)]
    assert len(set(prices)) == 3
    fresh = monte_carlo_european(S0, K, T, r, sigma, 10_000, np.random.default_rng(42))[0]
    assert prices[0] == fresh


def test_option_type_rule():
    put = monte_carlo_european(S0, K, T, r, sigma, 1000, np.random.default_rng(42), option_type="Put")
    same = monte_carlo_european(S0, K, T, r, sigma, 1000, np.random.default_rng(42), option_type="put")
    assert put == same
    with pytest.raises(ValueError, match='option_type must be "call" or "put"'):
        monte_carlo_european(S0, K, T, r, sigma, 1000, np.random.default_rng(42), option_type="c")


def test_geometric_asian_closed_form():
    assert geometric_asian_call(S0, K, T, r, sigma, 12) == pytest.approx(5.9402, abs=5e-5)
    assert geometric_asian_call(S0, K, T, r, sigma, 252) == pytest.approx(5.5655, abs=5e-5)
    # One monitoring date, at expiry: an ordinary European call.
    assert geometric_asian_call(S0, K, T, r, sigma, 1) == pytest.approx(BLACK_SCHOLES_CALL, abs=1e-6)
    assert isinstance(geometric_asian_call(S0, K, T, r, sigma, 12), float)
    with pytest.raises(ValueError):
        geometric_asian_call(S0, K, T, r, sigma, 0)
    with pytest.raises(ValueError):
        geometric_asian_call(S0, 0, T, r, sigma, 12)


@pytest.mark.parametrize("n_steps", [12, 252])
def test_geometric_asian_simulation_matches_the_closed_form(n_steps):
    rng = np.random.default_rng(42)
    price, standard_error = monte_carlo_asian_call(S0, K, T, r, sigma, n_steps, 100_000, rng, average="geometric")
    assert abs(price - geometric_asian_call(S0, K, T, r, sigma, n_steps)) < 3 * standard_error
    assert 0.02 < standard_error < 0.03


def test_arithmetic_asian_call():
    rng = np.random.default_rng(42)
    arithmetic, standard_error = monte_carlo_asian_call(S0, K, T, r, sigma, 12, 100_000, rng)
    rng = np.random.default_rng(42)
    geometric, _ = monte_carlo_asian_call(S0, K, T, r, sigma, 12, 100_000, rng, average="geometric")
    # Reference for seed 42 (loose): 6.1650 with standard error 0.0270.
    assert arithmetic == pytest.approx(6.1650, abs=1e-3)
    assert standard_error == pytest.approx(0.0270, abs=1e-3)
    # An arithmetic mean is never below the geometric mean of the same prices,
    # and an average is less volatile than the final price.
    assert geometric < arithmetic < BLACK_SCHOLES_CALL


def test_asian_with_one_date_is_the_european_call():
    asian = monte_carlo_asian_call(S0, K, T, r, sigma, 1, 50_000, np.random.default_rng(42))
    european = monte_carlo_european(S0, K, T, r, sigma, 50_000, np.random.default_rng(42))
    assert asian == pytest.approx(european, rel=1e-12)


def test_asian_average_excludes_the_starting_price():
    # A strike far below every price: payoff is average - K on every path, so
    # the price is the discounted mean of the average minus the discounted strike.
    n_steps, n_paths, low_strike = 4, 2000, 1.0
    price, _ = monte_carlo_asian_call(S0, low_strike, T, r, sigma, n_steps, n_paths, np.random.default_rng(5))
    _, paths = simulate_gbm_paths(S0, r, sigma, T, n_steps, n_paths, np.random.default_rng(5))
    expected = np.exp(-r * T) * (paths[1:].mean(axis=0) - low_strike).mean()
    assert price == pytest.approx(expected, rel=1e-12)


def test_asian_rejects_an_unknown_average():
    with pytest.raises(ValueError, match='average must be "arithmetic" or "geometric"'):
        monte_carlo_asian_call(S0, K, T, r, sigma, 12, 100, np.random.default_rng(42), average="median")


@pytest.mark.parametrize("bad_n_paths", [1, 0, 10.5])
def test_pricers_reject_too_few_paths_before_drawing(bad_n_paths):
    # A standard error needs two paths. The check comes before the simulation,
    # so a call that raises must leave the generator exactly where it was.
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError, match="n_paths"):
        monte_carlo_european(S0, K, T, r, sigma, bad_n_paths, rng)
    with pytest.raises(ValueError, match="n_paths"):
        monte_carlo_asian_call(S0, K, T, r, sigma, 12, bad_n_paths, rng)
    assert rng.standard_normal() == np.random.default_rng(42).standard_normal()


def test_pricers_reject_other_bad_input_before_drawing():
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError, match="option_type"):
        monte_carlo_european(S0, K, T, r, sigma, 100, rng, option_type="c")
    with pytest.raises(ValueError, match="sigma"):
        monte_carlo_european(S0, K, T, r, -0.2, 100, rng)
    with pytest.raises(ValueError, match="n_steps"):
        monte_carlo_asian_call(S0, K, T, r, sigma, 0, 100, rng)
    with pytest.raises(ValueError, match="average"):
        monte_carlo_asian_call(S0, K, T, r, sigma, 12, 100, rng, average="median")
    for bad_strike in (0, -5):
        with pytest.raises(ValueError, match="K must be positive"):
            monte_carlo_european(S0, bad_strike, T, r, sigma, 100, rng)
        with pytest.raises(ValueError, match="K must be positive"):
            monte_carlo_asian_call(S0, bad_strike, T, r, sigma, 12, 100, rng)
    assert rng.standard_normal() == np.random.default_rng(42).standard_normal()


def test_pricers_work_with_two_paths():
    # Two paths is the smallest run that has a standard error. Work both numbers
    # out from the two draws with the formulas, not with the module's functions.
    # The strike is low enough that both payoffs are positive whatever the draws.
    low_strike = 50
    price, standard_error = monte_carlo_european(S0, low_strike, T, r, sigma, 2, np.random.default_rng(42))
    z = np.random.default_rng(42).standard_normal(2)
    prices_at_expiry = S0 * np.exp((r - sigma ** 2 / 2) * T + sigma * np.sqrt(T) * z)
    first, second = np.exp(-r * T) * (prices_at_expiry - low_strike)
    assert first > 0 and second > 0
    assert price == pytest.approx((first + second) / 2, rel=1e-12)
    # For two numbers the sample standard deviation is |a - b| / sqrt(2),
    # so the standard error is |a - b| / 2.
    assert standard_error == pytest.approx(abs(first - second) / 2, rel=1e-12)
    assert standard_error > 0
