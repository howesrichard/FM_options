"""Loading and cleaning the S&P 500 option chain, and the forward price implied by put-call parity.

Taught in notebook 6 (6_implied_volatility.ipynb). Import it from a notebook with:

    from option_chain import load_option_chain, clean_option_chain, implied_forward

The data file is data/spx_option_chain_2025-01-29.csv; data/README.md
describes it. The file is found relative to this module, so the functions
work whatever folder the notebook is run from.
"""

import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CHAIN_FILE = os.path.join(DATA_DIR, "spx_option_chain_2025-01-29.csv")
QUOTE_DATE = pd.Timestamp("2025-01-29")

_COLUMN_NAMES = {
    "Expiration Date": "expiry",
    "Last Sale": "last",
    "Net": "net_change",
    "Bid": "bid",
    "Ask": "ask",
    "Volume": "volume",
    "IV": "vendor_iv",
    "Delta": "vendor_delta",
    "Gamma": "vendor_gamma",
    "Open Interest": "open_interest",
    "Strike": "strike",
    "Type": "option_type",
    "Index Spot": "spot",
}


def load_option_chain(path=None, quote_date=QUOTE_DATE):
    """Read the option chain file into a DataFrame with tidy column names.

    Nothing is dropped and no missing value is filled: one row for each
    option in the file.

    Parameters
    ----------
    path : path of the CSV file; None means the committed file CHAIN_FILE
    quote_date : the date the quotes were taken, used to count the days to
        each expiry (the file itself has no quote-date column)

    Returns
    -------
    A DataFrame with these 16 columns:
    expiry : expiry date (datetime)
    last : last traded price, in index points
    net_change : change in the last price on the day
    bid, ask : bid and ask prices, in index points (taken to be closing
        quotes; the file does not record the time they were taken)
    volume : contracts traded on the day
    vendor_iv : implied volatility computed by the data vendor, as a decimal
    vendor_delta, vendor_gamma : the vendor's delta and gamma
    open_interest : contracts outstanding
    strike : strike price, in index points
    option_type : "call" or "put" (lower case)
    spot : the index level (the same in every row)
    days_to_expiry : calendar days from quote_date to expiry
    T : time to expiry in years, days_to_expiry / 365
    mid : the mid price, (bid + ask) / 2
    """
    if path is None:
        path = CHAIN_FILE
    chain = pd.read_csv(path).rename(columns=_COLUMN_NAMES)
    chain["expiry"] = pd.to_datetime(chain["expiry"])
    chain["option_type"] = chain["option_type"].str.lower()
    chain["days_to_expiry"] = (chain["expiry"] - pd.Timestamp(quote_date)).dt.days
    chain["T"] = chain["days_to_expiry"] / 365
    chain["mid"] = (chain["bid"] + chain["ask"]) / 2
    return chain


def clean_option_chain(chain, min_days=7, min_bid=0.5):
    """Keep only the quotes that can be trusted for an implied volatility.

    Three filters, applied in this order:

    1. Drop every row whose (expiry, strike, option_type) occurs more than
       once. The file merges two option series that expire on the same day
       and does not say which row belongs to which. Only the duplicated
       rows go: a few strikes of those expiries are listed once and stay
       (118 rows of the committed file), and an expiry made of such
       leftovers should not be used for a parity fit or a smile.
    2. Keep options with at least min_days calendar days to expiry.
    3. Keep quotes with bid >= min_bid and ask > bid.

    Parameters
    ----------
    chain : a DataFrame returned by load_option_chain
    min_days : fewest calendar days to expiry that is kept
    min_bid : lowest bid price that is kept, in index points

    Returns
    -------
    A new DataFrame with the same columns, sorted by expiry, strike and
    option_type, with a fresh index starting at 0. The input is not changed.
    """
    key = ["expiry", "strike", "option_type"]
    cleaned = chain[~chain.duplicated(key, keep=False)]
    cleaned = cleaned[cleaned["days_to_expiry"] >= min_days]
    cleaned = cleaned[(cleaned["bid"] >= min_bid) & (cleaned["ask"] > cleaned["bid"])]
    return cleaned.sort_values(key).reset_index(drop=True)


def implied_forward(strikes, call_prices, put_prices):
    """Back out the forward price and the discount factor from call and put prices.

    Put-call parity for one expiry, written with the forward price F and the
    discount factor DF, says

        call - put = DF * (F - strike)

    for every strike. So call - put plotted against the strike is a straight
    line with slope -DF and intercept DF * F. The function fits that line
    with np.polyfit and reads DF and F off it.

    Parameters
    ----------
    strikes : strike prices, one for each call and put pair (at least 2)
    call_prices : call prices at those strikes, same expiry
    put_prices : put prices at those strikes, same expiry

    Returns
    -------
    A tuple (forward, discount_factor) of two floats: the forward price for
    delivery at the expiry, and the value today of 1 paid at the expiry.

    Raises
    ------
    ValueError
        If there are fewer than 2 strikes, if the three inputs do not have
        the same length, or if the fitted slope is not negative (call minus
        put must fall as the strike rises).
    """
    strikes = np.asarray(strikes, dtype=float)
    call_prices = np.asarray(call_prices, dtype=float)
    put_prices = np.asarray(put_prices, dtype=float)
    if not len(strikes) == len(call_prices) == len(put_prices):
        raise ValueError("strikes, call_prices and put_prices must have the same length")
    if len(strikes) < 2:
        raise ValueError("need call and put prices at two or more strikes")
    slope, intercept = np.polyfit(strikes, call_prices - put_prices, 1)
    if slope >= 0:
        raise ValueError("call minus put should fall as the strike rises; check the prices")
    discount_factor = -slope
    forward = intercept / discount_factor
    return float(forward), float(discount_factor)
