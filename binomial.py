"""Cox-Ross-Rubinstein (CRR) binomial trees for European and American options.

Taught in notebook 2 (2_binomial_model.ipynb). Import it from a notebook with:

    from binomial import crr_parameters, binomial_tree, binomial_price

Conventions: S0 is the share price today, K the strike price, T the time to
expiry in years, r the continuously compounded risk-free rate as a decimal a
year, sigma the annualised volatility as a decimal, and n_steps the number of
time steps in the tree.
"""

import matplotlib.pyplot as plt
import numpy as np


def _check_option_type(option_type):
    """Return option_type in lower case, or raise ValueError if it is not a call or a put."""
    if not isinstance(option_type, str) or option_type.lower() not in ("call", "put"):
        raise ValueError(f'option_type must be "call" or "put", got {option_type!r}')
    return option_type.lower()


def _payoff(share_prices, K, option_type):
    """Exercise value of a call or a put (option_type already in lower case)."""
    if option_type == "call":
        return np.maximum(share_prices - K, 0.0)
    return np.maximum(K - share_prices, 0.0)


def crr_parameters(T, r, sigma, n_steps):
    """Compute the up factor, down factor, risk-neutral probability and step length.

    dt = T / n_steps
    u = exp(sigma * sqrt(dt))
    d = 1 / u
    p = (exp(r * dt) - d) / (u - d)

    Parameters
    ----------
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility as a decimal, positive
    n_steps : number of time steps, a whole number of at least 1

    Returns
    -------
    A tuple (u, d, p, dt): the up factor, the down factor, the risk-neutral
    probability of an up move, and the length of one step in years.

    Raises
    ------
    ValueError
        If n_steps is not a whole number of at least 1, if T or sigma is not
        positive, or if d < exp(r * dt) < u fails (then p would not lie
        between 0 and 1; more steps cure it).
    """
    if isinstance(n_steps, bool) or n_steps != int(n_steps) or n_steps < 1:
        raise ValueError(f"n_steps must be a whole number of at least 1, got {n_steps}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    growth = np.exp(r * dt)
    if not d < growth < u:
        raise ValueError("no-arbitrage condition d < exp(r * dt) < u fails: use more steps")
    p = (growth - d) / (u - d)
    return u, d, p, dt


def binomial_tree(S0, K, T, r, sigma, n_steps, option_type="call", american=False):
    """Build the whole CRR tree of share prices and option values, for display.

    Written with plain loops so that each line can be read against a hand
    calculation. Use binomial_price when you only want the price.

    Both trees are indexed [ups, step]: the row is the number of up moves so
    far and the column is the time step. Entries with ups > step cannot be
    reached and hold nan.

    Parameters
    ----------
    S0 : share price today, positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility as a decimal, positive
    n_steps : number of time steps, a whole number of at least 1
    option_type : "call" or "put" (upper or lower case)
    american : False for European exercise (only at expiry); True to allow
        exercise at every node

    Returns
    -------
    A tuple (share_tree, option_tree) of two NumPy arrays, each of shape
    (n_steps + 1, n_steps + 1). share_tree[ups, step] is
    S0 * u ** ups * d ** (step - ups); option_tree[0, 0] is the price today.

    Raises
    ------
    ValueError
        If S0 or K is not positive, if option_type is not "call" or "put", or
        for any reason crr_parameters raises.
    """
    option_type = _check_option_type(option_type)
    if S0 <= 0:
        raise ValueError(f"S0 must be positive, got {S0}")
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    u, d, p, dt = crr_parameters(T, r, sigma, n_steps)
    n_steps = int(n_steps)

    share_tree = np.full((n_steps + 1, n_steps + 1), np.nan)
    option_tree = np.full((n_steps + 1, n_steps + 1), np.nan)

    # Share prices, forwards in time.
    for step in range(n_steps + 1):
        for ups in range(step + 1):
            share_tree[ups, step] = S0 * u ** ups * d ** (step - ups)

    # Option values at expiry are the payoffs.
    for ups in range(n_steps + 1):
        option_tree[ups, n_steps] = _payoff(share_tree[ups, n_steps], K, option_type)

    # Backward induction: discounted risk-neutral expected value of the two next nodes.
    discount = np.exp(-r * dt)
    for step in range(n_steps - 1, -1, -1):
        for ups in range(step + 1):
            value = discount * (
                p * option_tree[ups + 1, step + 1] + (1 - p) * option_tree[ups, step + 1]
            )
            if american:
                exercise_value = _payoff(share_tree[ups, step], K, option_type)
                value = max(value, exercise_value)
            option_tree[ups, step] = value

    return share_tree, option_tree


def binomial_price(S0, K, T, r, sigma, n_steps, option_type="call", american=False):
    """Price a European or American option on a CRR tree.

    Gives the same number as binomial_tree(...)[1][0, 0] but keeps only one
    column of the tree at a time, as a NumPy array, so it is fast enough for
    thousands of steps.

    Parameters
    ----------
    S0 : share price today, positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility as a decimal, positive
    n_steps : number of time steps, a whole number of at least 1
    option_type : "call" or "put" (upper or lower case)
    american : False for European exercise (only at expiry); True to allow
        exercise at every node

    Returns
    -------
    The option price today, as a float.

    Raises
    ------
    ValueError
        If S0 or K is not positive, if option_type is not "call" or "put", or
        for any reason crr_parameters raises.
    """
    option_type = _check_option_type(option_type)
    if S0 <= 0:
        raise ValueError(f"S0 must be positive, got {S0}")
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    u, d, p, dt = crr_parameters(T, r, sigma, n_steps)
    n_steps = int(n_steps)

    ups = np.arange(n_steps + 1)
    share_prices = S0 * u ** ups * d ** (n_steps - ups)
    values = _payoff(share_prices, K, option_type)
    discount = np.exp(-r * dt)
    for step in range(n_steps - 1, -1, -1):
        # Share prices one step earlier: the node with `ups` up moves at `step`
        # is the node with `ups` up moves at `step + 1`, with one down move undone.
        share_prices = share_prices[: step + 1] * u
        values = discount * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            values = np.maximum(values, _payoff(share_prices, K, option_type))
    return float(values[0])


def plot_binomial_tree(share_tree, option_tree=None, ax=None):
    """Draw a small binomial tree with the share price at every node.

    You do not need to read this function to follow notebook 2; it only draws.
    Each node sits at (step, 2 * ups - step), so an up move goes up one unit
    and a down move goes down one unit.

    Parameters
    ----------
    share_tree : the first array returned by binomial_tree
    option_tree : the second array returned by binomial_tree; if given, the
        option value is written under the share price at every node
    ax : a Matplotlib axes to draw on; if None a new figure is created

    Returns
    -------
    The Matplotlib axes that was drawn on.

    Raises
    ------
    ValueError
        If the tree has more than 10 steps (the labels would overlap; the
        picture is meant for 6 steps or fewer), or if option_tree does not
        have the same shape as share_tree.
    """
    share_tree = np.asarray(share_tree, dtype=float)
    n_steps = share_tree.shape[0] - 1
    if n_steps > 10:
        raise ValueError(f"the tree has {n_steps} steps; plot_binomial_tree draws at most 10")
    if option_tree is not None:
        option_tree = np.asarray(option_tree, dtype=float)
        if option_tree.shape != share_tree.shape:
            raise ValueError("option_tree must have the same shape as share_tree")

    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 1.6 * (n_steps + 1)), max(4, 1.1 * (n_steps + 1))))

    # Grey lines from each node to the two nodes that follow it.
    for step in range(n_steps):
        for ups in range(step + 1):
            height = 2 * ups - step
            ax.plot([step, step + 1], [height, height + 1], color="lightgrey", zorder=1)
            ax.plot([step, step + 1], [height, height - 1], color="lightgrey", zorder=1)

    # A labelled box at every node.
    for step in range(n_steps + 1):
        for ups in range(step + 1):
            label = f"{share_tree[ups, step]:.2f}"
            if option_tree is not None:
                label = label + f"\n{option_tree[ups, step]:.2f}"
            ax.text(
                step, 2 * ups - step, label, ha="center", va="center", fontsize=9, zorder=2,
                bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "grey"},
            )

    ax.set_xlim(-0.5, n_steps + 0.5)
    ax.set_ylim(-n_steps - 1, n_steps + 1)
    ax.set_xticks(range(n_steps + 1))
    ax.set_yticks([])
    ax.set_xlabel("Time step")
    if option_tree is None:
        ax.set_title("Share price at each node")
    else:
        ax.set_title("Share price (top) and option value (bottom) at each node")
    return ax
