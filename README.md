# FM_options: pricing options three ways

This week you value an option in three different ways and see that the three agree. You start
with payoffs, profit and put-call parity, which need no model at all. You then price an option on
a binomial tree, first by hand and then in code, and watch the tree converge to the Black-Scholes
formula you met in week 1. You simulate share prices and price by Monte Carlo, with a standard
error that says how far to trust the answer. Finally you turn the formula around: you back the
implied volatility out of real S&P 500 option quotes with a root finder, plot the volatility
smile, and discount with the zero curve you built in week 3.

One example runs through every notebook so that numbers can be compared across methods: share
price 100, strike 100, one year to expiry, a risk-free rate of 5% and volatility of 20%.

## Where this fits

Week 6 of 6. Before this: FM_portfolio_optimisation (week 5). After this: nothing in this
sequence; a module on risk follows later in the course.

## Before you start

You need the following from earlier weeks. Each notebook repeats the pointer where it uses the idea.

| From | What you need |
|---|---|
| Week 1, [FM_intro](https://github.com/howesrichard/FM_intro/tree/main) | Writing functions and the `black_scholes_call` function ([notebook 6](https://github.com/howesrichard/FM_intro/blob/main/6_working_with_functions.ipynb)); NumPy arrays, pandas and Matplotlib ([notebook 8](https://github.com/howesrichard/FM_intro/blob/main/8_using_libraries.ipynb)) |
| Week 2, FM_equity_research | `assert` and `raise`; adjusted prices; annualised volatility |
| Week 3, FM_yield_curve | Continuous compounding and discount factors; the `ZeroCurve` class; `scipy.optimize.brentq`; `pytest` |
| Week 4, FM_momentum | `fig, ax = plt.subplots()`; simple and log returns; a fitted straight line |
| Week 5, FM_portfolio_optimisation | Two-dimensional NumPy arrays and `axis`; mean return against compound return |

## Getting started in a Codespace

1. **Open this repository in a Codespace.** On the repository page click the green **Code**
   button, choose the **Codespaces** tab, then **Create codespace on main**. The Codespace
   installs the libraries in `requirements.txt` for you while it starts.
2. **Open the first notebook**, `1_payoffs_and_parity.ipynb`. When VS Code asks for a kernel,
   choose **Python 3**.
3. Work through the notebooks in number order.

If a notebook reports a missing library, open a terminal (menu **Terminal > New Terminal**) and run:

```bash
pip install -r requirements.txt
```

Notebook 7 can also use the curve classes you wrote in week 3. They are an optional extra
install, described in that notebook. Without them the notebook still runs and uses one flat rate.

## Contents

Sections and exercises marked "optional" can be skipped without losing the thread; notebook 8 is
optional as a whole. The times are estimates.

| Notebook | What you learn | Core (minutes) | With optional (minutes) |
|---|---|---|---|
| `1_payoffs_and_parity.ipynb` | The vocabulary of options, payoff and profit diagrams, moneyness, simple strategies, put-call parity | 65 | 75 |
| `2_binomial_model.ipynb` | Pricing by replication on a one-step tree, the risk-neutral probability, the Cox-Ross-Rubinstein tree, convergence, an American put, and this week's "Using AI well" section | 95 | 105 |
| `3_black_scholes.ipynb` | The assumptions, the formula for calls and puts, what N(d1) and N(d2) are, delta and vega | 80 | 90 |
| `4_simulating_share_prices.ipynb` | Log returns, geometric Brownian motion, simulating many paths reproducibly, lognormal prices, a look at real BHP returns | 55 | 80 |
| `5_monte_carlo_pricing.ipynb` | Why pricing uses the risk-free rate as the drift, pricing by simulation, the standard error, convergence, an Asian option | 85 | 100 |
| `6_implied_volatility.ipynb` | Implied volatility with `brentq`, cleaning a real option chain, the forward price from put-call parity, the volatility smile | 70 | 90 |
| `7_discounting_with_a_curve.ipynb` | Discounting option payoffs with the week 3 zero curve in place of one flat rate | 30 | 45 |
| `8_extensions_optional.ipynb` | Optional: the other Greeks, an implied volatility surface, delta hedging, a barrier option, variance reduction | 0 (optional) | 120 |
| Total | | 480 (8 hours) | 705 (11 hours 45 minutes) |

The notebooks import their pricing code from five modules. Each is taught in a notebook before it
is used as a tool.

| Module | What it holds | Taught in |
|---|---|---|
| `binomial.py` | Tree parameters, the binomial tree, a fast tree pricer, a tree drawing | Notebook 2 |
| `black_scholes.py` | Call and put prices, delta, vega, the other Greeks, implied volatility | Notebook 3 (`implied_volatility` in notebook 6) |
| `monte_carlo.py` | Simulating share prices, Monte Carlo prices with standard errors, an Asian call | Notebooks 4 and 5 |
| `option_chain.py` | Loading and cleaning the option chain, the forward price from put-call parity | Notebook 6 |
| `discounting.py` | Discount factors and zero rates from the week 3 curve, with a flat-rate fallback | Notebook 7 |

| Path | Contents |
|---|---|
| `tests/` | `pytest` tests that hold the modules to known values. Run them from the repository root with `python3 -m pytest` |
| `data/` | The data files the notebooks read (see below) |
| `tools/` | For maintainers; you do not need it |
| `output/` | Not committed. Nothing in the core notebooks writes a file |

## Data

The notebooks run offline from these files. [`data/README.md`](data/README.md) gives the source,
date, columns and caveats of each.

| File | What it is |
|---|---|
| `data/bhp_prices.csv` | Adjusted daily closing prices of BHP (`BHP.AX`), 2021 to 2025, for notebook 4 |
| `data/spx_option_chain_2025-01-29.csv` | Quotes for S&P 500 index options, taken to be from the close of one day, for notebooks 6 and 8 |
| `data/zero_curve_2026-12-16.csv` | A copy of the zero curve bootstrapped in week 3, for notebook 7 |

## Using AI assistants

**Using AI assistants.** In week 1 you were asked not to use AI coding assistants. From week 2
onward you may use them, for example GitHub Copilot or a chat assistant, on two conditions. You must
understand your code and be able to explain any line of it when asked. And anything you submit must
say how you used AI: which tool, for what, and how you checked the result. Never paste API keys,
passwords or other people's personal information into an assistant. Notebook 2 has a short section,
"Using AI well", on how to specify a task, check the answer against a value you already know, and
what to do when the answer is wrong.

## Getting help

- **`ModuleNotFoundError`**: run `pip install -r requirements.txt` in the terminal, check that the
  notebook's kernel is **Python 3**, then restart the kernel.
- **Notebook 7 says the week 3 curve package was not found**: that is expected unless you ran the
  optional install step in that notebook. The notebook works without it and uses a flat rate.
  If the install step itself reports that it cannot find `v1.0.0`, the tagged release of week 3
  has not been published yet, and the flat rate is what you will see until it is.
- **A simulation number differs from the text**: check the seed in `np.random.default_rng(...)`,
  then run **Restart Kernel and Run All** so the cells run in order.
- **A test fails**: run `python3 -m pytest` from the repository root, not from inside `tests/`, and
  read the last lines of the output first.
- Otherwise ask in the course forum or at the next session.

## Glossary additions

These add to the glossaries of the earlier weeks.

| Term | Meaning in this course |
|---|---|
| **option, call, put** | A right, not an obligation, to buy (call) or sell (put) the underlying at the strike price. |
| **expiry** | The last date the option can be exercised. One word: not "expiration", not "maturity" (maturity is for bonds, week 3). |
| **share** | Used throughout; "stock" only in quoted names. |
| **premium** | The price paid for an option. |
| **holder, writer** | The buyer (long) and the seller (short) of the option. |
| **European, American** | Exercisable only at expiry; exercisable at any time up to expiry. |
| **payoff, profit** | What the option pays at expiry; payoff less the premium. |
| **in, at, out of the money** | Exercising now would pay something; strike equals the share price; exercising now would pay nothing. |
| **intrinsic value, time value** | What exercising now would pay; the rest of the option's price. |
| **put-call parity** | `C + K exp(-rT) = P + S0` for European options on a share paying no dividends. |
| **replication** | Building a portfolio of shares and cash with the same payoff as the option. |
| **risk-neutral probability** | The probability under which the share's expected return equals the risk-free rate; a pricing device, not a forecast. |
| **delta, vega** | Change in option price per 1 change in the share price; per 1.00 change in volatility. |
| **geometric Brownian motion (GBM)** | The model in which log returns are normal, independent between periods, with constant volatility. |
| **Monte Carlo** | Estimating a price by averaging over simulated outcomes. |
| **standard error** | The standard deviation of an estimate: sample standard deviation divided by the square root of the number of paths. |
| **path-dependent option** | One whose payoff depends on prices before expiry, for example an Asian (average-price) option. |
| **monitoring dates** | The dates on which a path-dependent option looks at the price. |
| **implied volatility** | The volatility that makes the Black-Scholes formula return the market price. |
| **volatility smile (or skew)** | Implied volatility plotted against strike for one expiry. |
| **forward price** | The price agreed today for delivery at a future date. |
| **mid price** | The average of the bid and the ask. |

In formulas and prose, today's share price is `S0` and the price at expiry is `S_T`. The functions
in `black_scholes.py` keep week 1's parameter name `S` for today's price, so that calls written in
week 1 still work.

## Licence

See [LICENSE](LICENSE).
