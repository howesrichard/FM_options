"""Discount factors from the week 3 zero curve, with a flat-rate fallback.

Taught in notebook 7 (7_discounting_with_a_curve.ipynb). Import it from a
notebook with:

    from discounting import CURVE_AVAILABLE, load_zero_curve, curve_discount_factor

The curve object is the ZeroCurve class you wrote in week 3 (FM_yield_curve).
It is an optional extra: if the week 3 package is installed, ZeroCurve is
imported from it; if not, CURVE_AVAILABLE is False and the two curve_
functions still work with a single flat rate. INSTALL_COMMAND holds the
command that installs the week 3 package.

Conventions: every rate is continuously compounded, as a decimal a year;
every time is in years. The curve file is found relative to this module, so
the functions work whatever folder the notebook is run from.
"""

import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CURVE_FILE = os.path.join(DATA_DIR, "zero_curve_2026-12-16.csv")
INSTALL_COMMAND = 'pip install "fm-yield-curve @ git+https://github.com/howesrichard/FM_yield_curve@v1.0.0"'

try:
    from curve_classes_and_functions import ZeroCurve   # the class written in week 3 (FM_yield_curve)
    CURVE_AVAILABLE = True
except ImportError:
    ZeroCurve = None
    CURVE_AVAILABLE = False


def _require_curve_package():
    """Raise ImportError with the install command if the week 3 package is missing."""
    if not CURVE_AVAILABLE:
        raise ImportError(
            "the week 3 curve package (fm-yield-curve) is not installed. To install it: "
            + INSTALL_COMMAND
        )


def load_zero_curve(path=None):
    """Load a zero curve from a CSV file into a week 3 ZeroCurve.

    The file needs the columns maturity_years and zero_rate. Each row is
    added with curve.add_zero_rate(maturity, rate), in increasing order of
    maturity. A discount_factor column, if present, is not used here (the
    curve works discount factors out from the zero rates).

    Parameters
    ----------
    path : path of the CSV file; None means the committed file CURVE_FILE,
        a copy of the curve bootstrapped in week 3

    Returns
    -------
    A ZeroCurve object (the week 3 class).

    Raises
    ------
    ImportError
        If the week 3 package is not installed (CURVE_AVAILABLE is False).
        The message gives the install command.
    """
    _require_curve_package()
    if path is None:
        path = CURVE_FILE
    nodes = pd.read_csv(path).sort_values("maturity_years")
    curve = ZeroCurve()
    for maturity, rate in zip(nodes["maturity_years"], nodes["zero_rate"]):
        curve.add_zero_rate(float(maturity), float(rate))
    return curve


def flat_zero_curve(rate, max_maturity=30.0):
    """Build a week 3 ZeroCurve that has the same zero rate at every maturity.

    Parameters
    ----------
    rate : the zero rate, continuously compounded, as a decimal a year
    max_maturity : the last maturity the curve covers, in years

    Returns
    -------
    A ZeroCurve object with one node, at max_maturity.

    Raises
    ------
    ImportError
        If the week 3 package is not installed (CURVE_AVAILABLE is False).
        The message gives the install command.
    """
    _require_curve_package()
    curve = ZeroCurve()
    curve.add_zero_rate(float(max_maturity), float(rate))
    return curve


def curve_discount_factor(T, curve=None, flat_rate=None):
    """Value today of 1 paid at time T, from a zero curve or from one flat rate.

    With no curve (curve=None) the result is exp(-flat_rate * T). This is the
    fallback used when the week 3 package is not installed.

    With a curve, the result comes from the curve, with two rules at the ends
    (the same rules as week 3):
    - from 0 up to the first node the zero rate is flat at the first node's
      rate, so the result is exp(-first_rate * T);
    - beyond the last node the function refuses to guess and raises an error.

    Parameters
    ----------
    T : time of the payment in years, 0 or more
    curve : a week 3 ZeroCurve, or None to use flat_rate
    flat_rate : the rate used when curve is None, continuously compounded,
        as a decimal a year; ignored when a curve is given

    Returns
    -------
    The discount factor, as a float (1.0 at T = 0).

    Raises
    ------
    ValueError
        If T is negative, if T is beyond the last node of the curve, if the
        curve has no nodes, or if neither a curve nor a flat_rate is given.
    """
    if T < 0:
        raise ValueError(f"T must not be negative, got {T}")
    if curve is None:
        if flat_rate is None:
            raise ValueError("give either a curve or a flat_rate")
        return float(np.exp(-flat_rate * T))
    nodes = sorted(
        (float(maturity), float(rate))
        for maturity, rate in zip(curve.maturities, curve.zero_rates)
        if maturity > 0
    )
    if not nodes:
        raise ValueError("the curve has no nodes")
    first_maturity, first_rate = nodes[0]
    last_maturity = nodes[-1][0]
    if T > last_maturity:
        raise ValueError(f"T = {T} is beyond the last curve node ({last_maturity} years)")
    if T <= first_maturity:
        return float(np.exp(-first_rate * T))
    return float(curve.get_discount_factor(T))


def curve_zero_rate(T, curve=None, flat_rate=None):
    """Continuously compounded zero rate to time T, from a curve or from one flat rate.

    Defined from the discount factor: zero rate = -ln(DF(T)) / T, so that
    DF(T) = exp(-zero_rate * T). With no curve it returns flat_rate.

    Parameters
    ----------
    T : time in years, positive
    curve : a week 3 ZeroCurve, or None to use flat_rate
    flat_rate : the rate used when curve is None, continuously compounded,
        as a decimal a year; ignored when a curve is given

    Returns
    -------
    The zero rate as a decimal a year, as a float.

    Raises
    ------
    ValueError
        If T is not positive, or for any reason curve_discount_factor raises.
    """
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    return float(-np.log(curve_discount_factor(T, curve, flat_rate)) / T)
