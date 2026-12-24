# Card 3: an up-and-out call by simulation

**The task.** Write, by delegation, `up_and_out_call(S0, K, barrier, T, r, sigma, n_dates, n_paths, rng)`. It returns two floats, `(price, standard_error)`, from a Monte Carlo simulation.

**The idea.** An up-and-out call is an ordinary call with one more clause: if the share price is at or above the `barrier` on any monitoring date, the option is knocked out and pays nothing. Otherwise it pays `max(S_T - K, 0)` at expiry. The payoff depends on the whole path, so simulating the final price alone is not enough. `simulate_gbm_paths(S0, mu, sigma, T, n_steps, n_paths, rng)` in `monte_carlo.py` returns `times` and `paths`: one column for each path, one row for each date, with today in row 0. For pricing, `mu` is `r`.

**Choose this card if** you liked the lab and want a longer task. It is the hardest to specify, because the contract has more to say.

## Known values

All with `S0=100, K=100, T=1, r=0.05, sigma=0.20, n_dates=12, n_paths=100_000` and `rng=np.random.default_rng(42)`.

| Check | Barrier | Expected | Where it comes from |
|---|---|---|---|
| 1 | 130 | **In-out parity.** On the same paths, the up-and-out price plus the price of the up-and-in call (which pays only if the barrier **was** reached) equals the ordinary call, to within 1e-10 | Notebook 8, section 4 |
| 2 | 1,000,000 | The barrier is out of reach, so the answer equals the ordinary call on the same paths, to within 1e-10 | Notebook 8, section 4 |
| 3 | 130 | 4.2349, to within 0.0001, with a standard error of 0.022 | Notebook 8, section 4 |

For "the same paths", make a second generator with the same seed in your test, and simulate again:

```python
times, paths = simulate_gbm_paths(100, 0.05, 0.20, 1, 12, 100_000, np.random.default_rng(42))
touched = paths.max(axis=0) >= 130            # one True or False for each path
ordinary = np.maximum(paths[-1] - 100, 0)     # the ordinary call's payoff on each path
```

The up-and-in payoff is `ordinary * touched`. `monte_carlo_estimate(payoffs, np.exp(-0.05))` turns an array of payoffs into `(price, standard_error)`.

## Limits to put in your specification

- Draw the paths with one call to `simulate_gbm_paths`, using the `rng` passed in. Without this line checks 1 to 3 cannot hold exactly, because the paths would differ.
- It may use `simulate_gbm_paths` and `monte_carlo_estimate` from `monte_carlo.py`, and nothing else from the course modules.
