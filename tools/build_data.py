"""Maintainers only. Check the committed data files, or rebuild the BHP snapshot.

    python3 tools/build_data.py              check the md5 of the three files in data/
    python3 tools/build_data.py --download   download BHP again first (changes notebook 4's numbers)
"""
import hashlib
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EXPECTED_MD5 = {
    "bhp_prices.csv": "d6a82ef17331e86f48b421708738e8c1",
    "zero_curve_2026-12-16.csv": "a00b68ee9508d02c445a224d6288461f",
    "spx_option_chain_2025-01-29.csv": "432855855233586851d4d57e25dbd93d",
}


def download_bhp():
    """Download BHP.AX adjusted closes from Yahoo Finance and overwrite data/bhp_prices.csv."""
    import yfinance as yf
    prices = yf.download("BHP.AX", start="2021-01-01", end="2026-01-01", auto_adjust=True,
                         progress=False, multi_level_index=False)
    out = prices[["Close"]].round(4).rename(columns={"Close": "BHP.AX"})
    out.index.name = "Date"
    out.to_csv(os.path.join(DATA_DIR, "bhp_prices.csv"))


if __name__ == "__main__":
    if "--download" in sys.argv:
        download_bhp()
    for name, expected in EXPECTED_MD5.items():
        with open(os.path.join(DATA_DIR, name), "rb") as file:
            actual = hashlib.md5(file.read()).hexdigest()
        print(name, "OK" if actual == expected else "CHANGED: " + actual)
