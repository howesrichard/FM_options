# FM_options: pricing options three ways, and machine learning (Day 6)

Day 6, the last day of the Financial Modelling course, a six-day taught course for people who work
or want to work in finance and are new to Python. In the morning you price options three ways,
and check the answers against each other: by building a copy of the option from shares and
borrowing, with the Black-Scholes formula, and by simulation. After lunch you turn the formula around and read a
**volatility smile** out of real S&P 500 option quotes. You then hide the formula from a small
**neural network**, let it learn option prices from examples, and find out where it fails. The day
ends with an AI session in which you run a whole delegation to an agent yourself.

One example runs through every notebook so that numbers can be compared across methods: share
price 100, strike 100, one year to expiry, a risk-free rate of 5% and volatility of 20%.

## The six days

| Day | Repository | Subject |
|---|---|---|
| 1 | [FM_intro](https://github.com/howesrichard/FM_intro) | Python, pandas and Git: the tools for the rest of the course |
| 2 | [FM_equity_research](https://github.com/howesrichard/FM_equity_research) | Data and valuation: prices, financial statements, a discounted cash flow model, Excel and a PDF report |
| 3 | [FM_yield_curve](https://github.com/howesrichard/FM_yield_curve) | Classes, bank bills and bonds, and a zero curve bootstrapped from market yields |
| 4 | [FM_momentum](https://github.com/howesrichard/FM_momentum) | Backtesting done properly, with momentum as the case study |
| 5 | [FM_portfolio_optimisation](https://github.com/howesrichard/FM_portfolio_optimisation) | Building portfolios from data, and what goes wrong |
| **6 (today)** | **[FM_options](https://github.com/howesrichard/FM_options)** | **Pricing options three ways, and an introduction to machine learning** |

## Before the day

- **Pre-work**: the [FM_intro app](https://howesrichard.github.io/FM_intro/python_basics_app/), completed before
  Day 1: functions, loops, lists and dictionaries, the terminal and Git.
- **Day 1 (FM_intro)**: importing your own module, the `black_scholes_call` function, NumPy arrays, pandas
  and Matplotlib.
- **Day 2 (FM_equity_research)**: `assert` and `raise`, real data in a DataFrame, and how to specify
  a task for an AI assistant.
- **Day 3 (FM_yield_curve)**: continuous compounding, discount factors, `scipy.optimize.brentq`, and
  `pytest`.
- **Day 4 (FM_momentum)**: `fig, ax = plt.subplots()`, a fitted straight line, and delegating to an
  agent.
- **Day 5 (FM_portfolio_optimisation)**: in-sample against out-of-sample, and reviewing an agent's
  work.

There is nothing to prepare for Day 6 itself.

## What you will be able to do by the end of the day

1. Draw payoff and profit diagrams in code, and use put-call parity to check a set of quotes.
2. Price a European option with the Black-Scholes functions, explain each input, check a price three
   ways, and say why pricing uses the risk-free rate.
3. Price the same option by Monte Carlo with a standard error, reproducibly.
4. Back out an implied volatility with `brentq`, and read a volatility smile from real quotes.
5. Explain how a model learns from examples (data, parameters, loss, training, testing), show where
   a trained network fails, and relate that to why a language model can be fluent and wrong.

## Run sheet

Times are a guide, and the instructor may move them.

| Time | Min | Activity | Notebook and section |
|---|---|---|---|
| 09:00 | 15 | Opening: quiz on Day 5, today's outcomes | |
| 09:15 | 31 | What options are, payoff at expiry, profit, a protective put | Notebook 1, sections 1 to 5 |
| 09:46 | 4 | **Hands-on**: plot the protective put | Notebook 1, end of section 5 |
| 09:50 | 8 | Put-call parity | Notebook 1, section 6 |
| 09:58 | 8 | **Hands-on**: check four quotes, and find the arbitrage in a fifth | Notebook 1, exercise 1 |
| 10:06 | 13 | Pricing by building a copy, without and with interest | Notebook 2, sections 1 and 2 |
| 10:19 | 4 | **Hands-on**: price the put with `p` | Notebook 2, end of section 2 |
| 10:23 | 7 | Time in hand | |
| 10:30 | 15 | *Break* | |
| 10:45 | 16 | The Black-Scholes formula, piece by piece | Notebook 3, sections 1 to 4 |
| 11:01 | 6 | **Hands-on**: a put, a call, and parity between them | Notebook 3, exercise 1 |
| 11:07 | 14 | The module, price charts, three checks | Notebook 3, sections 5 to 7 |
| 11:21 | 8 | Delta (3 minutes **hands-on**), vega, where volatility comes from | Notebook 3, sections 8 to 10 |
| 11:29 | 10 | Simulation: the recipe, and which growth rate to use | Notebook 5, sections 1 and 2 |
| 11:39 | 13 | Pricing in four steps, and the standard error | Notebook 5, sections 3 to 5 |
| 11:52 | 3 | **Hands-on**: your own seed | Notebook 5, end of section 5 |
| 11:55 | 30 | **Lab**: Monte Carlo reproduces Black-Scholes | Day 6 Lab 1 |
| 12:25 | 5 | Time in hand | |
| 12:30 | 60 | *Lunch* | |
| 13:30 | 16 | Implied volatility with `brentq` | Notebook 6, sections 1 and 2 |
| 13:46 | 6 | **Hands-on**: make your own test data and recover the volatility | Notebook 6, exercise 1 |
| 13:52 | 21 | A real option chain, the forward price, the smile | Notebook 6, sections 3 to 6 |
| 14:13 | 3 | **Hands-on**: read the smile | Notebook 6, end of section 6 |
| 14:16 | 5 | What the smile says, and what is after class | Notebook 6, section 7 |
| 14:21 | 30 | **Machine learning**: examples, a straight line, a network, testing it (5 minutes **hands-on**) | Notebook 9, sections 1 to 5 |
| 14:51 | 9 | Time in hand | |
| 15:00 | 15 | *Break* | |
| 15:15 | 31 | **Machine learning**: overfitting, where the network fails (8 minutes **hands-on**), language models | Notebook 9, sections 6 to 10 |
| 15:46 | 44 | **AI session 5**: the capstone, and responsible use | [ai_session/](ai_session/AI_5_capstone_and_responsible_use.ipynb) |
| 16:30 | 15 | Time in hand | |
| 16:45 | 15 | Course close: what you built in six days, the assessed tasks, feedback | |

## Contents

Notebooks 1, 2, 3, 5, 6 and 9 each have a **Part A, in class**, and a **Part B, going further**, for
after class. Part A runs on its own, and nothing later in the day depends on a Part B. Notebooks 4,
7 and 8 are extension notebooks, for after class as a whole. Exercises have collapsed solutions. The
after-class times are estimates.

| Notebook | In class (Part A) | Min | After class | Min |
|---|---|---|---|---|
| [1_payoffs_and_parity.ipynb](1_payoffs_and_parity.ipynb) | The vocabulary of options, payoff and profit diagrams, a protective put, put-call parity | 51 | Moneyness, a covered call, parity when the interest rate rises | 50 |
| [2_binomial_model.ipynb](2_binomial_model.ipynb) | Pricing by replication on a one-step tree, the risk-neutral probability | 17 | The Cox-Ross-Rubinstein tree in code, convergence to Black-Scholes, an American put | 85 |
| [3_black_scholes.ipynb](3_black_scholes.ipynb) | The assumptions, the formula for calls and puts, what N(d1) and N(d2) are, delta and vega | 44 | `d2` in words, the input checks, the tree's delta, more on vega | 45 |
| [4_simulating_share_prices.ipynb](4_simulating_share_prices.ipynb) | | 0 | Log returns, geometric Brownian motion, many paths, a look at real BHP returns | 80 |
| [5_monte_carlo_pricing.ipynb](5_monte_carlo_pricing.ipynb) | Why pricing uses the risk-free rate, pricing by simulation, the standard error | 26 | Convergence, the module's versions, an Asian option, an Euler step | 70 |
| [6_implied_volatility.ipynb](6_implied_volatility.ipynb) | Implied volatility with `brentq`, a real option chain, the forward price from parity, the smile | 49 | Cleaning one filter at a time, four expiries | 80 |
| [7_discounting_with_a_curve.ipynb](7_discounting_with_a_curve.ipynb) | | 0 | Discounting option payoffs with Day 3's zero curve in place of one flat rate | 45 |
| [8_extensions_optional.ipynb](8_extensions_optional.ipynb) | | 0 | The other Greeks, an implied volatility surface, delta hedging, a barrier option, variance reduction | 120 |
| [9_machine_learning_prices_an_option.ipynb](9_machine_learning_prices_an_option.ipynb) | How a model learns, a neural network that prices calls, overfitting, where it fails, language models | 61 | Another squashing function, better inputs, how much data is enough, remedies for overfitting | 60 |
| [ai_session/AI_5_capstone_and_responsible_use.ipynb](ai_session/AI_5_capstone_and_responsible_use.ipynb) | A delegation from specification to disclosure, responsible use | 44 | A fault the tests miss, a second card | 30 |

If you have time for only one after class, choose notebook 2, Part B: it builds the tree that
connects this morning's one-step argument to the formula.

## The lab

**Day 6 Lab 1: Monte Carlo reproduces Black-Scholes** (11:55, 30 minutes, in pairs). You write your
own Monte Carlo pricer that reports its standard error, test it across five strikes, and check a
call and a put against each other with parity. The labs are not in this repository. The instructor
distributes the lab on the day; save it in this repository's top folder, beside the modules, so that
its imports work. Git ignores it there, so your answers are not committed by accident.

## The AI session

**AI session 5: capstone, and responsible use** (15:46, 44 minutes), in
[ai_session/](ai_session/AI_5_capstone_and_responsible_use.ipynb). In pairs you choose one of three
cards: [an American put on a tree](ai_session/cards/card_1_american_put.md),
[an implied volatility solver](ai_session/cards/card_2_implied_volatility.md) or
[an up-and-out call by simulation](ai_session/cards/card_3_up_and_out_call.md). You write the
specification and the tests, hand the code to an agent, review what comes back and disclose how it
was made. The session then turns to confidentiality, disclosure and accountability;
[RESPONSIBLE_USE.md](ai_session/RESPONSIBLE_USE.md) is one page to keep. The session notebook also has a
version for when Copilot is not available.

## Using AI assistants

**Using AI assistants.** On Day 1 you were asked not to use AI coding assistants. From Day 2
onward you may use them, for example GitHub Copilot or a chat assistant, on two conditions. You must
understand your code and be able to explain any line of it when asked. And anything you submit must
say how you used AI: which tool, for what, and how you checked the result. Never paste API keys,
passwords or other people's personal information into an assistant.

Today's AI session, at 15:46, is about running a whole delegation yourself and using these tools
responsibly at work.

## Getting started in a Codespace

1. **Open this repository in a Codespace.** On the repository page click the green **Code**
   button, choose the **Codespaces** tab, then **Create codespace on main**. It takes a few
   minutes to start, and it installs the libraries in `requirements.txt` for you.
2. **Open the first notebook**, `1_payoffs_and_parity.ipynb`. When VS Code asks for a kernel,
   choose **Python 3**.
3. **If an import fails** with `ModuleNotFoundError`, open a terminal
   (menu **Terminal > New Terminal**), run the line below, then restart the kernel.

   ```bash
   pip install -r requirements.txt
   ```

Last tested on 24 December 2026 with Python 3.13, numpy 2.5, scipy 1.18 and scikit-learn 1.10.0.

Notebook 7, after class, can also use the curve classes of Day 3. They are an optional extra
install, described in that notebook. Without them it still runs and uses one flat rate.

## Data

The notebooks run offline from these files. [data/README.md](data/README.md) gives the source,
date, columns and caveats of each.

| File | What it is | Used in |
|---|---|---|
| `data/bhp_prices.csv` | Adjusted daily closing prices of BHP (`BHP.AX`), 2021 to 2025 | Notebook 4 |
| `data/spx_option_chain_2025-01-29.csv` | Quotes for S&P 500 index options, taken to be from the close of one day | Notebooks 6 and 8 |
| `data/zero_curve_2026-12-16.csv` | A copy of the zero curve bootstrapped on Day 3 | Notebook 7 |

Notebook 9 reads no file: it makes its own examples with the Black-Scholes formula.

## The modules, tests and tools

The notebooks import their pricing code from five modules.

| Module | What it holds | Taught in |
|---|---|---|
| [binomial.py](binomial.py) | Tree parameters, the binomial tree, a fast tree pricer, a tree drawing | Notebook 2, Part B |
| [black_scholes.py](black_scholes.py) | Call and put prices, delta, vega, the other Greeks, implied volatility | Notebook 3 (`implied_volatility` in notebook 6) |
| [monte_carlo.py](monte_carlo.py) | Simulating share prices, Monte Carlo prices with standard errors, an Asian call | Notebook 4, and notebook 5, Part B |
| [option_chain.py](option_chain.py) | Loading and cleaning the option chain, the forward price from put-call parity | Notebook 6 |
| [discounting.py](discounting.py) | Discount factors and zero rates from Day 3's curve, with a flat-rate fallback | Notebook 7 |

**Tests.** The [tests/](tests/) folder holds `pytest` tests that compare the modules, and the main
results of notebook 9, with known values. Run them from the repository folder with:

```bash
python3 -m pytest
```

Without the optional Day 3 package, 27 of them are skipped. That is expected.

**Tools.** The [tools/](tools/) folder is for the people who maintain the course. One script checks or
rebuilds the data files, and two check the notebooks: that Part A runs without Part B, and that every
pointer to a section or an exercise resolves. You do not need to run any of them.

In formulas and prose, today's share price is `S0` and the price at expiry is `S_T`. The functions in
`black_scholes.py` keep Day 1's parameter name `S` for today's price, so that calls written on Day 1
still work. Rates are continuously compounded and written as decimals: 0.05 is 5%.

## Getting help

- **`ModuleNotFoundError`**: run `pip install -r requirements.txt` in the terminal, check that the
  notebook's kernel is **Python 3**, then restart the kernel. If the missing module is one of the five
  above, check that the file you are running is in the repository's top folder.
- **`TypeError` when you subtract or print a price**: `black_scholes_call` returns two values. Write
  `price, delta = black_scholes_call(...)`.
- **A simulation number differs from the text**: check the seed in `np.random.default_rng(...)`,
  then run **Restart Kernel and Run All** so the cells run in order.
- **A network's last digits differ from the text** in notebook 9: small differences between
  computers are normal, above all after long training.
- **`NameError` after lunch or a break**: the kernel has stopped. Run the notebook again from the top.
- **Notebook 7 says the Day 3 curve package was not found**: that is expected unless you ran the
  optional install step in that notebook. It works without the package and uses a flat rate. The
  same holds if the install step reports that it cannot find `v1.0.0`.
- **A test fails**: run `python3 -m pytest` from the repository folder, not from inside `tests/`, and
  read the last lines of the output first. The three tests in `ai_session/capstone/` fail until you
  write them.
- Otherwise ask the instructor, or the person next to you.

## Glossary additions

Terms new today. They add to the glossaries of the earlier days. The basics (ticker, library, module,
notebook, Codespace) are in the FM_intro README.

| Term | Meaning in this course |
|---|---|
| **option, call, put** | A right, not an obligation, to buy (call) or sell (put) the underlying at the strike price. |
| **expiry** | The last date the option can be exercised. One word: not "expiration", not "maturity" (maturity is for bonds, Day 3). |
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
| **standard error** | The standard deviation of an estimate, which says how uncertain it is. For a Monte Carlo price: the sample standard deviation divided by the square root of the number of paths. |
| **path-dependent option** | One whose payoff depends on prices before expiry, for example an Asian (average-price) option. |
| **monitoring dates** | The dates on which a path-dependent option looks at the price. |
| **implied volatility** | The volatility that makes the Black-Scholes formula return the market price. |
| **volatility smile (or skew)** | Implied volatility plotted against strike for one expiry. |
| **forward price** | The price agreed today for delivery at a future date. |
| **mid price** | The average of the bid and the ask. |
| **example, data** | One set of inputs with its known answer; the collection a model learns from. |
| **parameters** | The numbers inside a model that training adjusts. |
| **loss** | One number that says how wrong a model is on its examples. Training makes it smaller. |
| **training set, test set** | The examples a model learns from; examples kept apart to measure its error on new cases. |
| **training range** | The range of inputs the examples cover. Outside it a model still answers, without a warning. |
| **neural network** | A model built from many small units, each a weighted sum followed by a squashing function. |
| **overfitting** | Learning the noise in the examples: the error on them keeps falling while the error on new cases rises. |
| **mean absolute error** | The average size of the error, ignoring its sign. |
| **token** | A word or part of a word: the piece of text a language model predicts next. |
| **language model** | A network trained to give a probability to every possible next token. |
| **capstone** | A final task that uses the whole course: here, one delegation from specification to disclosure. |

## Renamed in the six-day refit

In December 2026 the repository was refitted from self-study to one taught day. No file was renamed.
Notebook 9 and the folder `ai_session/` are new, and most notebooks were split into Part A and Part B.
Use these tables to follow an older reference.

| Notebook | Old section: new section |
|---|---|
| `1_payoffs_and_parity.ipynb` | 1 to 4: unchanged; 5: G1; 6: 5 (protective put) and G2 (covered call, both strategies on one chart); 7: 6, with the comparison of interest rates in G3 |
| `2_binomial_model.ipynb` | 1: unchanged; 2: 2, with the put by replication in G1; 3: G2; 4: G3; 5: G4; 6: G5; 7: G6; 8: G7; 9: `ai_session/AI_5_capstone_and_responsible_use.ipynb` |
| `3_black_scholes.ipynb` | 1 to 10: unchanged, except that parts of 4, 5, 8 and 9 are now G1, G2, G3 and G4 |
| `5_monte_carlo_pricing.ipynb` | 1 to 5: unchanged, except that "Why one step was enough" and the return to 20 paths are G1; 6: G2; 7: G3; 8: G4; 9: G5; 10: G6 |
| `6_implied_volatility.ipynb` | 1 to 3: unchanged; 4: 4 (the module's function) and G1 (one filter at a time); 5 and 6: unchanged; 7: G2; 8: 7 |
| `4_simulating_share_prices.ipynb`, `7_discounting_with_a_curve.ipynb`, `8_extensions_optional.ipynb` | unchanged, and wholly after class |

Exercise numbers changed in two notebooks, where the exercise done in class is now exercise 1.

| Old exercises | New exercises |
|---|---|
| `1_payoffs_and_parity.ipynb`: 1, 2, 3, 4, 5 | 2, 3, 4, 5, 6 (exercise 1 is new) |
| `6_implied_volatility.ipynb`: 1, 2, 3, 4, 5 | 2, 1, 3, 4, 5 |

The modules, their public names and the data files kept their names.

## Licence

MIT. See [LICENSE](LICENSE).
