# Card 1: an American put on a tree

**The task.** Write, by delegation, `american_put_crr(S0, K, T, r, sigma, n_steps)`. It returns one float: the price of an American put on a Cox-Ross-Rubinstein (CRR) binomial tree.

**The idea.** An American put can be exercised on any date up to expiry. A tree is this morning's one-step model repeated many times. Start from the payoffs at expiry and work back to today. At every node, the option is worth the larger of holding it (the discounted `p`-weighted average of the next two nodes) and exercising it now.

**Choose this card if** you have read notebook 2 Part B, or are willing to read G3, G4 and G7 afterwards. Its specification is mostly written for you, in section 2 of the session notebook.

## Known values

| Check | Inputs | Expected | Where it comes from |
|---|---|---|---|
| 1 | `S0=100, K=100, T=1, r=0.05, sigma=0.20, n_steps=1000` | 6.0896, to within 0.001 | Notebook 2, Part B, G7 |
| 2 | The same with `r=0` | Equal to the European put, 7.9636. The course's own price is `binomial_price(100, 100, 1, 0.0, 0.20, 1000, option_type="put")` | Notebook 2, Part B, G7: with no interest to earn there is nothing to gain by exercising early |
| 3 | The inputs of check 1 with `n_steps=3` | 6.4996, to within 0.0001 | Notebook 2, Part B, G7: a tree small enough to check by hand |

## Limits to put in your specification

- NumPy only.
- Do not import or call anything from `binomial.py` in the new function. Its `binomial_price` already does the job with `american=True`, so calling it would pass every test and do none of the work.
