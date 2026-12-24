# Data used in week 6

### bhp_prices.csv
What it is:        Daily prices of BHP Group (ASX code BHP, Yahoo Finance ticker BHP.AX).
Source:            Yahoo Finance, through the yfinance library (version 1.9.0).
Retrieved:         23 December 2026.
How it was made:   yf.download("BHP.AX", start="2021-01-01", end="2026-01-01", auto_adjust=True),
                   Close column rounded to 4 decimals and renamed BHP.AX. The call is in
                   tools/build_data.py.
Shape:             1,264 rows by 2 columns; 2021-01-04 to 2025-12-31.
Columns and units: Date (YYYY-MM-DD); BHP.AX (Australian dollars a share, 4 decimals).
Price basis:       adjusted close (dividends and splits; not the price that traded on the day).
Missing values:    none.
Caveats:           Yahoo's adjusted prices are not audited and are recalculated after every
                   dividend, so a new download gives different numbers. Whether this snapshot may
                   be redistributed under Yahoo's terms is for the course owner to confirm.

### spx_option_chain_2025-01-29.csv
What it is:        Quotes for options on the S&P 500 index (SPX), taken to be from the close of one
                   day. The file does not record the time of the quotes.
Source:            Not recorded. The layout matches a delayed-quotes download from Cboe. The
                   original source is for the course owner to confirm.
Retrieved:         Not recorded. (Snapshot date: taken to be 29 January 2025. The file has no
                   quote-date column; the index level in it, 6039.3101, matches the S&P 500 close
                   reported for that day: the Associated Press market report "How major US stock
                   indexes fared Wednesday, 1/29/2025" gives 6,039.31, as archived at
                   https://archives.lincolndailynews.com/2025/Jan/30/NEWS/business_b.shtml)
How it was made:   Moved unchanged from FM_equity_research (example_files/spx_options_combined.csv).
                   It cannot be rebuilt from a script.
Shape:             24,858 rows by 13 columns: 12,429 calls and 12,429 puts, 56 expiries from
                   2025-01-29 to 2030-12-20, strikes 200 to 12,000.
Columns and units: Expiration Date, Last Sale, Net, Bid, Ask, Volume, IV, Delta, Gamma,
                   Open Interest, Strike, Type, Index Spot. Prices and strikes are in index points
                   (US dollars). IV is a decimal (0.1357 means 13.57%) computed by the data vendor.
Price basis:       not a price file.
Missing values:    none (no empty cell in any column). Nothing is filled by the loader.
Caveats:           (1) 6,748 rows share their (expiry, strike, type) with one other row, in the
                   five monthly expiries 2025-02-21, 03-21, 04-17, 05-16 and 06-20: two option
                   series that expire on the same day were merged and the series name was dropped.
                   (2) 408 rows expire on the quote date. (3) Many Last Sale prices are stale and
                   lie outside the quoted bid and ask: use the mid price. (4) Index Spot is the
                   index close, which need not have been taken at the same moment as the option
                   quotes. (5) A few quotes that pass notebook 6's three filters are still too wide
                   to use: the 2026-02-20 call at strike 5450 is quoted 897.5 bid, 977.5 ask.
                   Notebook 6 handles the first four in its text and the fifth in the solution to
                   exercise 4. Whether this file may be redistributed is for the course owner to
                   confirm.

### zero_curve_2026-12-16.csv
What it is:        The zero curve you bootstrapped in week 3 (FM_yield_curve): Australian dollar
                   zero rates for 16 December 2026.
Source:            A copy of data/zero_curve_2026-12-16.csv in FM_yield_curve. That file was built
                   from Reserve Bank of Australia yields (statistical tables F1 and F2) for
                   16 December 2026; see the data README in FM_yield_curve.
Retrieved:         Copied 23 December 2026. (Snapshot date: 16 December 2026.)
How it was made:   Built in week 3 (python3 tools/build_data.py in FM_yield_curve), then copied
                   here byte for byte. It is not rebuilt in this repository.
Shape:             11 rows by 3 columns; maturities 0.25 to 5 years.
Columns and units: maturity_years (years); zero_rate (continuously compounded, decimal a year);
                   discount_factor (value today of 1 paid at that maturity).
Price basis:       not a price file.
Missing values:    none.
Caveats:           A teaching curve: the short end comes from bank bill rates and the rest from
                   government bond yields, and the bootstrap inputs between the published
                   maturities were interpolated (see week 3). The RBA's attribution wording and
                   terms of use are for the course owner to confirm.

The notebooks run from these files. Live downloads are optional (USE_LIVE_DATA = True in notebook 4)
and give different numbers. Rerunning tools/build_data.py with --download changes the numbers quoted
in the notebooks.
