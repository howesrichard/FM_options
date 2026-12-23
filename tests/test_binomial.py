"""Tests for binomial.py. Run from the repository root with: python3 -m pytest"""

import matplotlib

matplotlib.use("Agg")   # draw to memory: the tests never open a window

import matplotlib.pyplot as plt
import numpy as np
import pytest

from binomial import binomial_price, binomial_tree, crr_parameters, plot_binomial_tree
from black_scholes import black_scholes_call, black_scholes_put

# The week's standard example.
S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.20


@pytest.mark.parametrize(
    "n_steps, u, d, p",
    [
        (1, 1.221403, 0.818731, 0.577493),
        (2, 1.151910, 0.868123, 0.553908),
        (3, 1.122401, 0.890947, 0.543777),
    ],
)
def test_crr_parameters(n_steps, u, d, p):
    result = crr_parameters(T, r, sigma, n_steps)
    assert result == pytest.approx((u, d, p, T / n_steps), abs=1e-6)


def test_crr_parameters_other_set():
    assert crr_parameters(1, 0.05, 0.3, 4) == pytest.approx((1.161834, 0.860708, 0.504342, 0.25), abs=1e-6)


@pytest.mark.parametrize("n_steps", [0, -1, 2.5, True])
def test_crr_parameters_rejects_bad_step_counts(n_steps):
    with pytest.raises(ValueError, match="n_steps must be a whole number of at least 1"):
        crr_parameters(T, r, sigma, n_steps)


def test_crr_parameters_rejects_bad_inputs():
    with pytest.raises(ValueError):
        crr_parameters(0, r, sigma, 10)
    with pytest.raises(ValueError):
        crr_parameters(T, r, 0, 10)
    # A rate so high that exp(r * dt) is above u: the probability would be above 1.
    with pytest.raises(ValueError, match="no-arbitrage condition"):
        crr_parameters(1, 0.5, 0.2, 1)


def test_three_step_tree_shapes_and_share_prices():
    share_tree, option_tree = binomial_tree(S0, K, T, r, sigma, 3)
    assert share_tree.shape == (4, 4)
    assert option_tree.shape == (4, 4)
    expected = np.array([
        [100.0000, 89.0947, 79.3787, 70.7222],
        [np.nan, 112.2401, 100.0000, 89.0947],
        [np.nan, np.nan, 125.9784, 112.2401],
        [np.nan, np.nan, np.nan, 141.3982],
    ])
    assert share_tree == pytest.approx(expected, abs=5e-5, nan_ok=True)
    # Unreachable entries (more ups than steps) are nan in both trees.
    assert np.isnan(share_tree[2, 1]) and np.isnan(option_tree[2, 1])


def test_three_step_call_tree():
    _, option_tree = binomial_tree(S0, K, T, r, sigma, 3, "call")
    expected = np.array([
        [11.0439, 3.5007, 0.0000, 0.0000],
        [np.nan, 17.7139, 6.5459, 0.0000],
        [np.nan, np.nan, 27.6312, 12.2401],
        [np.nan, np.nan, np.nan, 41.3982],
    ])
    assert option_tree == pytest.approx(expected, abs=5e-5, nan_ok=True)


def test_three_step_put_trees_european_and_american():
    _, european = binomial_tree(S0, K, T, r, sigma, 3, "put")
    _, american = binomial_tree(S0, K, T, r, sigma, 3, "put", american=True)
    expected_european = np.array([
        [6.1668, 11.1275, 18.9684, 29.2778],
        [np.nan, 2.1954, 4.8930, 10.9053],
        [np.nan, np.nan, 0.0000, 0.0000],
        [np.nan, np.nan, np.nan, 0.0000],
    ])
    expected_american = expected_european.copy()
    expected_american[0, :3] = [6.4996, 11.8691, 20.6213]
    assert european == pytest.approx(expected_european, abs=5e-5, nan_ok=True)
    assert american == pytest.approx(expected_american, abs=5e-5, nan_ok=True)


CONVERGENCE = [
    # n_steps, European call, European put, American put
    (1, 12.162285, 7.285227, 7.285227),
    (2, 9.540501, 4.663444, 5.737654),
    (3, 11.043871, 6.166814, 6.499560),
    (4, 9.970523, 5.093465, 5.882800),
    (5, 10.805934, 5.928876, 6.367830),
    (10, 10.253409, 5.376351, 6.004259),
    (11, 10.611200, 5.734143, 6.213768),
    (50, 10.410692, 5.533634, 6.073728),
    (51, 10.485018, 5.607961, 6.117955),
    (100, 10.430612, 5.553554, 6.082354),
    (101, 10.467955, 5.590897, 6.104567),
    (500, 10.446585, 5.569528, 6.088810),
    (1000, 10.448584, 5.571527, 6.089595),
    (5000, 10.450184, 5.573126, 6.090219),
]


@pytest.mark.parametrize("n_steps, european_call, european_put, american_put", CONVERGENCE)
def test_binomial_price_reference_table(n_steps, european_call, european_put, american_put):
    assert binomial_price(S0, K, T, r, sigma, n_steps, "call") == pytest.approx(european_call, abs=1e-6)
    assert binomial_price(S0, K, T, r, sigma, n_steps, "put") == pytest.approx(european_put, abs=1e-6)
    assert binomial_price(S0, K, T, r, sigma, n_steps, "put", american=True) == pytest.approx(
        american_put, abs=1e-6)


@pytest.mark.parametrize("n_steps", [1, 2, 3, 7, 50])
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("american", [False, True])
def test_tree_and_fast_pricer_agree(n_steps, option_type, american):
    _, option_tree = binomial_tree(S0, K, T, r, sigma, n_steps, option_type, american)
    fast = binomial_price(S0, K, T, r, sigma, n_steps, option_type, american)
    assert fast == pytest.approx(option_tree[0, 0], abs=1e-10)
    assert isinstance(fast, float)


def test_tree_converges_to_black_scholes():
    call_error = binomial_price(S0, K, T, r, sigma, 1000) - black_scholes_call(S0, K, T, r, sigma)[0]
    assert call_error == pytest.approx(-0.001999, abs=1e-6)
    put_error = binomial_price(S0, K, T, r, sigma, 5000, "put") - black_scholes_put(S0, K, T, r, sigma)[0]
    assert abs(put_error) < 0.001


@pytest.mark.parametrize("n_steps", [1, 2, 3, 10, 101, 1000])
def test_put_call_parity_holds_on_the_tree(n_steps):
    call_price = binomial_price(S0, K, T, r, sigma, n_steps, "call")
    put_price = binomial_price(S0, K, T, r, sigma, n_steps, "put")
    assert call_price - put_price == pytest.approx(S0 - K * np.exp(-r * T), abs=1e-9)


@pytest.mark.parametrize("n_steps", [1, 3, 50, 500])
def test_american_call_equals_european_call_without_dividends(n_steps):
    european = binomial_price(S0, K, T, r, sigma, n_steps, "call")
    american = binomial_price(S0, K, T, r, sigma, n_steps, "call", american=True)
    assert american == pytest.approx(european, abs=1e-10)


def test_other_american_puts_at_1000_steps():
    assert binomial_price(100, 110, 1, 0.05, 0.2, 1000, "put", american=True) == pytest.approx(11.973757, abs=1e-6)
    assert black_scholes_put(100, 110, 1, 0.05, 0.2)[0] == pytest.approx(10.675325, abs=1e-6)
    # With r = 0 there is no reason to exercise early: American equals European.
    american = binomial_price(100, 100, 1, 0.0, 0.2, 1000, "put", american=True)
    european = binomial_price(100, 100, 1, 0.0, 0.2, 1000, "put")
    assert american == pytest.approx(7.963576, abs=1e-6)
    assert american == pytest.approx(european, abs=1e-10)
    # Deep in the money: exercise now.
    assert binomial_price(80, 100, 1, 0.05, 0.2, 1000, "put", american=True) == pytest.approx(20.0, abs=1e-9)
    assert black_scholes_put(80, 100, 1, 0.05, 0.2)[0] == pytest.approx(16.982362, abs=1e-6)


def test_illustrative_bhp_put_at_500_steps():
    assert binomial_price(45, 46, 0.25, 0.04, 0.25, 500, "put", american=True) == pytest.approx(2.585798, abs=1e-6)
    assert binomial_price(45, 46, 0.25, 0.04, 0.25, 500, "put") == pytest.approx(2.536732, abs=1e-6)


def test_option_type_rule():
    assert binomial_price(S0, K, T, r, sigma, 3, "Put") == pytest.approx(6.166814, abs=1e-6)
    assert binomial_tree(S0, K, T, r, sigma, 3, "CALL")[1][0, 0] == pytest.approx(11.043871, abs=1e-6)
    with pytest.raises(ValueError, match='option_type must be "call" or "put"'):
        binomial_price(S0, K, T, r, sigma, 3, "c")
    with pytest.raises(ValueError, match='option_type must be "call" or "put"'):
        binomial_tree(S0, K, T, r, sigma, 3, "c")


def test_bad_share_price_or_strike_raises():
    with pytest.raises(ValueError):
        binomial_price(0, K, T, r, sigma, 3)
    with pytest.raises(ValueError):
        binomial_tree(S0, -5, T, r, sigma, 3)
    with pytest.raises(ValueError):
        binomial_price(S0, K, T, r, sigma, 2.5)


def test_hand_calculations_follow_from_replication():
    # One step, 100 to 120 or 90, K = 100, r = 0.05, T = 1 (not a CRR tree: checked by hand).
    up, down, growth = 120.0, 90.0, np.exp(0.05)
    p = (growth - 0.9) / (1.2 - 0.9)
    assert p == pytest.approx(0.504237, abs=1e-6)
    call = np.exp(-0.05) * (p * 20 + (1 - p) * 0)
    put = np.exp(-0.05) * (p * 0 + (1 - p) * 10)
    assert call == pytest.approx(9.592901, abs=1e-6)
    assert put == pytest.approx(4.715844, abs=1e-6)
    delta = (20 - 0) / (up - down)
    borrow = delta * 100 - call
    assert delta == pytest.approx(2 / 3)
    assert borrow == pytest.approx(57.073765, abs=1e-6)
    assert call - put == pytest.approx(4.877058, abs=1e-6)


def test_plot_binomial_tree_draws_and_returns_axes():
    share_tree, option_tree = binomial_tree(S0, K, T, r, sigma, 3)
    ax = plot_binomial_tree(share_tree)
    labels = [text.get_text() for text in ax.texts]
    assert len(labels) == 10                      # 1 + 2 + 3 + 4 nodes
    assert "100.00" in labels and "141.40" in labels
    plt.close(ax.figure)

    figure, existing_ax = plt.subplots()
    returned = plot_binomial_tree(share_tree, option_tree, ax=existing_ax)
    assert returned is existing_ax
    assert "100.00\n11.04" in [text.get_text() for text in returned.texts]
    plt.close(figure)


def test_plot_binomial_tree_refuses_big_trees():
    share_tree, option_tree = binomial_tree(S0, K, T, r, sigma, 11)
    with pytest.raises(ValueError, match="at most 10"):
        plot_binomial_tree(share_tree, option_tree)
    small_tree, _ = binomial_tree(S0, K, T, r, sigma, 3)
    with pytest.raises(ValueError, match="same shape"):
        plot_binomial_tree(small_tree, option_tree)


def test_two_step_tree_by_hand():
    # Two steps of one year each, u = 1.2, d = 0.9, r = 0.05, K = 100 (not a CRR tree).
    growth = np.exp(0.05)
    discount = 1 / growth
    p = (growth - 0.9) / (1.2 - 0.9)
    call_up = discount * (p * 44 + (1 - p) * 8)
    call_down = discount * (p * 8 + (1 - p) * 0)
    call_today = discount * (p * call_up + (1 - p) * call_down)
    assert (call_up, call_down, call_today) == pytest.approx((24.877058, 3.837160, 13.741703), abs=1e-6)
    assert (call_up - call_down) / (120 - 90) == pytest.approx(0.701330, abs=1e-6)
    put_up = 0.0
    put_down = discount * (p * 0 + (1 - p) * 19)
    put_today = discount * (p * put_up + (1 - p) * put_down)
    assert (put_down, put_today) == pytest.approx((8.960103, 4.225444), abs=1e-6)
    assert call_today - put_today == pytest.approx(100 - 100 * np.exp(-0.10), abs=1e-12)
    # American put: at the down node (share 90) exercising pays 10, more than 8.960103.
    american_today = discount * (p * put_up + (1 - p) * max(put_down, 10.0))
    assert american_today == pytest.approx(4.715844, abs=1e-6)
