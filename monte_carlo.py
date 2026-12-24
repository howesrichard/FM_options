"""Simulating share prices under geometric Brownian motion, and Monte Carlo pricing.

Taught in notebook 4 (4_simulating_share_prices.ipynb: the two simulate
functions) and notebook 5 (5_monte_carlo_pricing.ipynb: the rest). Import it
from a notebook with:

    from monte_carlo import simulate_gbm_paths, monte_carlo_european

Conventions: S0 is the share price today, K the strike price, T the time in
years, r the continuously compounded risk-free rate as a decimal a year, mu
the growth rate of the expected share price as a decimal a year, and sigma the
annualised volatility as a decimal.

Random numbers: every function that simulates takes a NumPy random generator,
rng, as a required argument. Make one with np.random.default_rng(seed) and
pass it in. Nothing in this file keeps any random state of its own, so the
same seed always gives the same numbers.
"""

import numpy as np
from scipy.stats import norm


def _check_rng(rng):
    """Raise TypeError unless rng is a NumPy random generator."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy Generator, for example np.random.default_rng(42)")


def _check_positive(name, value):
    """Raise ValueError unless value is a positive number."""
    if not value > 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _check_count(name, value):
    """Raise ValueError unless value is a whole number of at least 1."""
    if isinstance(value, bool) or value != int(value) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, got {value}")


def _check_at_least_two_paths(n_paths):
    """Raise ValueError unless n_paths is a whole number of at least 2."""
    _check_count("n_paths", n_paths)
    if n_paths < 2:
        raise ValueError(f"n_paths must be at least 2 to estimate a standard error, got {n_paths}")


def _check_option_type(option_type):
    """Return option_type in lower case, or raise ValueError if it is not a call or a put."""
    if not isinstance(option_type, str) or option_type.lower() not in ("call", "put"):
        raise ValueError(f'option_type must be "call" or "put", got {option_type!r}')
    return option_type.lower()


def simulate_terminal_prices(S0, mu, sigma, T, n_paths, rng):
    """Simulate the share price at time T only, in one exact step.

    S_T = S0 * exp((mu - sigma ** 2 / 2) * T + sigma * sqrt(T) * z)

    where z is a standard normal draw. This is the exact distribution of the
    price under geometric Brownian motion, not an approximation, however
    large T is.

    Parameters
    ----------
    S0 : share price today, positive
    mu : growth rate of the expected share price as a decimal a year (use the
        risk-free rate r here when pricing an option)
    sigma : annualised volatility as a decimal, positive
    T : time horizon in years, positive
    n_paths : number of simulated prices, a whole number of at least 1
    rng : a NumPy random generator, for example np.random.default_rng(42)

    Returns
    -------
    A one-dimensional NumPy array of n_paths simulated prices at time T.

    Raises
    ------
    TypeError
        If rng is not a NumPy random generator (for example an integer seed).
    ValueError
        If S0, sigma or T is not positive, or n_paths is not a whole number
        of at least 1.
    """
    _check_rng(rng)
    _check_positive("S0", S0)
    _check_positive("sigma", sigma)
    _check_positive("T", T)
    _check_count("n_paths", n_paths)
    z = rng.standard_normal(int(n_paths))
    return S0 * np.exp((mu - sigma ** 2 / 2) * T + sigma * np.sqrt(T) * z)


def simulate_gbm_paths(S0, mu, sigma, T, n_steps, n_paths, rng):
    """Simulate whole share price paths under geometric Brownian motion.

    Time is cut into n_steps equal steps of length dt = T / n_steps. Each
    step multiplies the price by exp((mu - sigma ** 2 / 2) * dt +
    sigma * sqrt(dt) * z) with a fresh standard normal z. This is the exact
    step, so the prices at the step dates have the right distribution for any
    number of steps.

    Parameters
    ----------
    S0 : share price today, positive
    mu : growth rate of the expected share price as a decimal a year (use the
        risk-free rate r here when pricing an option)
    sigma : annualised volatility as a decimal, positive
    T : time horizon in years, positive
    n_steps : number of time steps, a whole number of at least 1
    n_paths : number of simulated paths, a whole number of at least 1
    rng : a NumPy random generator, for example np.random.default_rng(42)

    Returns
    -------
    A tuple (times, paths).
    times : array of n_steps + 1 times in years, from 0 to T.
    paths : array of shape (n_steps + 1, n_paths). Each column is one path.
        Row 0 is S0 for every path and the last row holds the prices at T.

    Raises
    ------
    TypeError
        If rng is not a NumPy random generator (for example an integer seed).
    ValueError
        If S0, sigma or T is not positive, or n_steps or n_paths is not a
        whole number of at least 1.
    """
    _check_rng(rng)
    _check_positive("S0", S0)
    _check_positive("sigma", sigma)
    _check_positive("T", T)
    _check_count("n_steps", n_steps)
    _check_count("n_paths", n_paths)
    n_steps = int(n_steps)
    n_paths = int(n_paths)

    dt = T / n_steps
    times = np.linspace(0, T, n_steps + 1)
    z = rng.standard_normal((n_steps, n_paths))
    log_returns = (mu - sigma ** 2 / 2) * dt + sigma * np.sqrt(dt) * z
    paths = np.empty((n_steps + 1, n_paths))
    paths[0] = S0
    paths[1:] = S0 * np.exp(np.cumsum(log_returns, axis=0))
    return times, paths


def monte_carlo_estimate(payoffs, discount_factor):
    """Turn simulated payoffs into a price and its standard error.

    price = mean of discount_factor * payoffs
    standard_error = sample standard deviation of discount_factor * payoffs,
                     divided by the square root of the number of payoffs

    Parameters
    ----------
    payoffs : the simulated payoffs at expiry, one for each path (a list or
        a one-dimensional array of at least 2 numbers)
    discount_factor : the value today of 1 paid at expiry, for example
        exp(-r * T)

    Returns
    -------
    A tuple (price, standard_error) of two floats. The true price lies within
    about two standard errors of the estimate in roughly 95 runs out of 100.

    Raises
    ------
    ValueError
        If there are fewer than 2 payoffs (a standard deviation needs two).
    """
    payoffs = np.asarray(payoffs, dtype=float)
    if payoffs.size < 2:
        raise ValueError(f"need at least 2 payoffs to estimate a standard error, got {payoffs.size}")
    discounted = discount_factor * payoffs
    price = discounted.mean()
    standard_error = discounted.std(ddof=1) / np.sqrt(len(discounted))
    return float(price), float(standard_error)


def monte_carlo_european(S0, K, T, r, sigma, n_paths, rng, option_type="call"):
    """Price a European call or put by Monte Carlo simulation.

    Simulates n_paths prices at expiry with growth rate r (the risk-neutral
    drift), takes the payoff on each, and discounts the average at r.

    Parameters
    ----------
    S0 : share price today, positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility as a decimal, positive
    n_paths : number of simulated prices, a whole number of at least 2
    rng : a NumPy random generator, for example np.random.default_rng(42)
    option_type : "call" or "put" (upper or lower case)

    Returns
    -------
    A tuple (price, standard_error) of two floats.

    Raises
    ------
    TypeError
        If rng is not a NumPy random generator.
    ValueError
        If option_type is not "call" or "put", if K is not positive, if
        n_paths is not a whole number of at least 2, or for any reason
        simulate_terminal_prices raises. Every check runs before a random number is drawn, so a
        call that raises leaves rng where it was.
    """
    option_type = _check_option_type(option_type)
    _check_positive("K", K)
    _check_at_least_two_paths(n_paths)
    S_T = simulate_terminal_prices(S0, r, sigma, T, n_paths, rng)
    if option_type == "call":
        payoffs = np.maximum(S_T - K, 0.0)
    else:
        payoffs = np.maximum(K - S_T, 0.0)
    return monte_carlo_estimate(payoffs, np.exp(-r * T))


def monte_carlo_asian_call(S0, K, T, r, sigma, n_steps, n_paths, rng, average="arithmetic"):
    """Price an Asian (average-price) call by Monte Carlo simulation.

    The payoff is max(average - K, 0), where the average is taken over the
    share prices on the monitoring dates. The option is discretely monitored
    at n_steps equally spaced dates: T / n_steps, 2 * T / n_steps, ..., T.
    Today's price S0 is not part of the average.

    Parameters
    ----------
    S0 : share price today, positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility as a decimal, positive
    n_steps : number of monitoring dates, a whole number of at least 1
    n_paths : number of simulated paths, a whole number of at least 2
    rng : a NumPy random generator, for example np.random.default_rng(42)
    average : "arithmetic" (the ordinary mean) or "geometric" (the n-th root
        of the product of the n prices)

    Returns
    -------
    A tuple (price, standard_error) of two floats.

    Raises
    ------
    TypeError
        If rng is not a NumPy random generator.
    ValueError
        If average is not "arithmetic" or "geometric", if K is not positive,
        if n_paths is not a whole number of at least 2, or for any reason
        simulate_gbm_paths raises. Every check runs before a random number is drawn, so a
        call that raises leaves rng where it was.
    """
    if average not in ("arithmetic", "geometric"):
        raise ValueError(f'average must be "arithmetic" or "geometric", got {average!r}')
    _check_positive("K", K)
    _check_at_least_two_paths(n_paths)
    _, paths = simulate_gbm_paths(S0, r, sigma, T, n_steps, n_paths, rng)
    monitored = paths[1:]
    if average == "arithmetic":
        averages = monitored.mean(axis=0)
    else:
        averages = np.exp(np.log(monitored).mean(axis=0))
    payoffs = np.maximum(averages - K, 0.0)
    return monte_carlo_estimate(payoffs, np.exp(-r * T))


def geometric_asian_call(S0, K, T, r, sigma, n_steps):
    """Exact price of a discretely monitored geometric-average Asian call.

    The geometric average of lognormal prices is itself lognormal, so this
    option has a closed-form price under the Black-Scholes assumptions. It is
    used as a known value to check the simulation against. The monitoring
    dates are the same as in monte_carlo_asian_call: T / n_steps,
    2 * T / n_steps, ..., T.

    With n = n_steps, the log of the average has
    mean      m = ln(S0) + (r - sigma ** 2 / 2) * T * (n + 1) / (2 * n)
    variance  v = sigma ** 2 * T * (n + 1) * (2 * n + 1) / (6 * n ** 2)
    and the price is exp(-r * T) * (exp(m + v / 2) * N(d1) - K * N(d2)) with
    d2 = (m - ln(K)) / sqrt(v) and d1 = d2 + sqrt(v).

    With n_steps = 1 the average is the price at expiry and the result is the
    Black-Scholes call price.

    Parameters
    ----------
    S0 : share price today, positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility as a decimal, positive
    n_steps : number of monitoring dates, a whole number of at least 1

    Returns
    -------
    The option price today, as a float.

    Raises
    ------
    ValueError
        If S0, K, sigma or T is not positive, or n_steps is not a whole
        number of at least 1.
    """
    _check_positive("S0", S0)
    _check_positive("K", K)
    _check_positive("sigma", sigma)
    _check_positive("T", T)
    _check_count("n_steps", n_steps)
    n = int(n_steps)
    mean_log = np.log(S0) + (r - sigma ** 2 / 2) * T * (n + 1) / (2 * n)
    variance_log = sigma ** 2 * T * (n + 1) * (2 * n + 1) / (6 * n ** 2)
    d2 = (mean_log - np.log(K)) / np.sqrt(variance_log)
    d1 = d2 + np.sqrt(variance_log)
    price = np.exp(-r * T) * (np.exp(mean_log + variance_log / 2) * norm.cdf(d1) - K * norm.cdf(d2))
    return float(price)
