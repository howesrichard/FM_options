"""Black-Scholes prices, Greeks and implied volatility for European options.

Taught in notebook 3 (3_black_scholes.ipynb); implied_volatility is taught in
notebook 6 (6_implied_volatility.ipynb). Import it from a notebook with:

    from black_scholes import black_scholes_call, black_scholes_put

Conventions used by every function in this file:

- S is the share price today (written S0 in the notebooks' formulas; the
  parameter keeps the name S that week 1 used, so week 1 calls still work).
- K is the strike price, in the same currency as S.
- T is the time to expiry in years.
- r is the continuously compounded risk-free rate as a decimal a year.
- sigma is the annualised volatility of the share's returns as a decimal.

S, K, T and sigma must be positive; anything else raises ValueError. Every
function except implied_volatility accepts single numbers or NumPy arrays.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _check_positive(S, K, T, sigma):
    """Raise ValueError unless every element of S, K, T and sigma is positive."""
    for name, value in (("S", S), ("K", K), ("T", T), ("sigma", sigma)):
        if not np.all(np.asarray(value, dtype=float) > 0):
            raise ValueError(f"{name} must be positive, got {value}")


def _check_option_type(option_type):
    """Return option_type in lower case, or raise ValueError if it is not a call or a put."""
    if not isinstance(option_type, str) or option_type.lower() not in ("call", "put"):
        raise ValueError(f'option_type must be "call" or "put", got {option_type!r}')
    return option_type.lower()


def black_scholes_d1_d2(S, K, T, r, sigma):
    """Compute the two intermediate terms d1 and d2 of the Black-Scholes formula.

    d1 = (ln(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    Parameters
    ----------
    S : share price today (spot), positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility of the share's returns as a decimal, positive

    Returns
    -------
    A tuple (d1, d2). Each is a single number for single-number inputs and a
    NumPy array for array inputs.

    Raises
    ------
    ValueError
        If S, K, T or sigma is not positive.
    """
    _check_positive(S, K, T, sigma)
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    d1 = (np.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def black_scholes_call(S, K, T, r, sigma):
    """Price a European call option with the Black-Scholes formula.

    Assumptions: European exercise (only at expiry), no dividends,
    constant annualised volatility and risk-free rate, and continuous
    compounding.

    price = S * N(d1) - K * exp(-r * T) * N(d2)

    Parameters
    ----------
    S : share price today (spot), positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility of the share's returns as a decimal, positive

    Returns
    -------
    A tuple (price, delta): the call price and its delta, which is
    N(d1), the sensitivity of the price to a small change in S.
    This is the same interface as black_scholes_call in week 1.

    Raises
    ------
    ValueError
        If S, K, T or sigma is not positive.
    """
    d1, d2 = black_scholes_d1_d2(S, K, T, r, sigma)
    price = S * norm.cdf(d1) - K * np.exp(-np.asarray(r, dtype=float) * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    return price, delta


def black_scholes_put(S, K, T, r, sigma):
    """Price a European put option with the Black-Scholes formula.

    Same assumptions as black_scholes_call.

    price = K * exp(-r * T) * N(-d2) - S * N(-d1)

    Parameters
    ----------
    S : share price today (spot), positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility of the share's returns as a decimal, positive

    Returns
    -------
    A tuple (price, delta): the put price and its delta, which is
    N(d1) - 1, a number between -1 and 0.

    Raises
    ------
    ValueError
        If S, K, T or sigma is not positive.
    """
    d1, d2 = black_scholes_d1_d2(S, K, T, r, sigma)
    price = K * np.exp(-np.asarray(r, dtype=float) * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    delta = norm.cdf(d1) - 1
    return price, delta


def black_scholes(S, K, T, r, sigma, option_type="call"):
    """Price a European call or put and return the price only.

    A convenience wrapper around black_scholes_call and black_scholes_put for
    code that chooses the option type with a string.

    Parameters
    ----------
    S : share price today (spot), positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility of the share's returns as a decimal, positive
    option_type : "call" or "put" (upper or lower case)

    Returns
    -------
    The option price (no delta).

    Raises
    ------
    ValueError
        If option_type is not "call" or "put", or if S, K, T or sigma is not
        positive.
    """
    option_type = _check_option_type(option_type)
    if option_type == "call":
        return black_scholes_call(S, K, T, r, sigma)[0]
    return black_scholes_put(S, K, T, r, sigma)[0]


def black_scholes_vega(S, K, T, r, sigma):
    """Compute vega: the change in the option price per 1.00 change in sigma.

    vega = S * n(d1) * sqrt(T), where n is the standard normal density.
    A call and a put with the same inputs have the same vega. Divide by 100
    for the change per volatility point (sigma going from 0.20 to 0.21).

    Parameters
    ----------
    S : share price today (spot), positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility of the share's returns as a decimal, positive

    Returns
    -------
    Vega, in currency per 1.00 of sigma.

    Raises
    ------
    ValueError
        If S, K, T or sigma is not positive.
    """
    d1, _ = black_scholes_d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def black_scholes_greeks(S, K, T, r, sigma, option_type="call"):
    """Compute the five standard sensitivities of a European option price.

    Used in the optional notebook 8. All values are in raw units, with no
    hidden division by 100 or by 365.

    Parameters
    ----------
    S : share price today (spot), positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    sigma : annualised volatility of the share's returns as a decimal, positive
    option_type : "call" or "put" (upper or lower case)

    Returns
    -------
    A dictionary with these keys:
    "delta" : change in price per 1 change in S
    "gamma" : change in delta per 1 change in S
    "vega" : change in price per 1.00 change in sigma (divide by 100 for
        one volatility point)
    "theta" : change in price per year of calendar time passing (divide by
        365 for one day)
    "rho" : change in price per 1.00 change in r (divide by 100 for one
        percentage point)

    Raises
    ------
    ValueError
        If option_type is not "call" or "put", or if S, K, T or sigma is not
        positive.
    """
    option_type = _check_option_type(option_type)
    d1, d2 = black_scholes_d1_d2(S, K, T, r, sigma)
    discounted_strike = K * np.exp(-np.asarray(r, dtype=float) * T)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T)
    time_decay = -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    if option_type == "call":
        delta = norm.cdf(d1)
        theta = time_decay - r * discounted_strike * norm.cdf(d2)
        rho = T * discounted_strike * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1
        theta = time_decay + r * discounted_strike * norm.cdf(-d2)
        rho = -T * discounted_strike * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_volatility(price, S, K, T, r, option_type="call", low=1e-4, high=5.0):
    """Find the volatility at which the Black-Scholes price equals a given price.

    Solves black_scholes(S, K, T, r, sigma, option_type) == price for sigma
    with scipy.optimize.brentq on the interval [low, high]. Single numbers
    only: call it once for each option.

    Parameters
    ----------
    price : the option price to match, in the same currency as S
    S : share price today (spot), positive
    K : strike price, positive
    T : time to expiry in years, positive
    r : continuously compounded risk-free rate as a decimal
    option_type : "call" or "put" (upper or lower case)
    low : lowest volatility searched, as a decimal
    high : highest volatility searched, as a decimal

    Returns
    -------
    The implied volatility as an annualised decimal (0.20 means 20%).

    Raises
    ------
    ValueError
        If price is not strictly inside the range of prices that some
        volatility can produce (for a call, from max(S - K * exp(-r * T), 0)
        to S; for a put, from max(K * exp(-r * T) - S, 0) to
        K * exp(-r * T)); if the answer lies outside [low, high]; if
        option_type is not "call" or "put"; or if S, K or T is not positive.
    """
    option_type = _check_option_type(option_type)
    _check_positive(S, K, T, 1.0)
    discounted_strike = K * np.exp(-r * T)
    if option_type == "call":
        lower, upper = max(S - discounted_strike, 0.0), S
    else:
        lower, upper = max(discounted_strike - S, 0.0), discounted_strike
    if not lower < price < upper:
        raise ValueError(
            f"price {price} is outside the no-arbitrage range ({lower:.4f}, {upper:.4f}) "
            f"for this {option_type}, so no volatility reproduces it"
        )

    def pricing_error(sigma):
        return black_scholes(S, K, T, r, sigma, option_type) - price

    if pricing_error(low) > 0 or pricing_error(high) < 0:
        raise ValueError(f"implied volatility is outside the search range {low} to {high}")
    return float(brentq(pricing_error, low, high))
