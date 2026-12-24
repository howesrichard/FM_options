# Card 2: an implied volatility solver

**The task.** Write, by delegation, `my_implied_vol(price, S, K, T, r, option_type)`. It returns one float: the volatility, as a decimal, at which the Black-Scholes price equals `price`. It uses `brentq`.

**The idea.** You did this after lunch. Write the pricing error as a function of the volatility alone, and let `brentq` find where it is zero. Some prices have no answer: a call cannot be worth less than `S - K * exp(-r * T)`.

**Choose this card if** you want a task whose every idea was covered in class today. It is the one to take if you cannot decide.

## Known values

| Check | Inputs | Expected | Where it comes from |
|---|---|---|---|
| 1 | A call and a put with `S=100, K=90, T=0.5, r=0.03`, each priced with `black_scholes(..., 0.30, option_type)` | 0.30 from both, to within 1e-8 | Notebook 6, Part A, section 2 (the round trip) and exercise 1 |
| 2 | `price=4.00, S=100, K=100, T=1, r=0.05`, a call | `ValueError`. The lowest possible price of this call is 4.8771 | Notebook 6, Part A, section 2, "Prices that have no implied volatility" |
| 3 | The call of check 2 at a price of 12.00 | 0.2411, and equal to `implied_volatility(12.00, 100, 100, 1, 0.05, "call")` to within 1e-8 | Notebook 6, Part A, section 2 |

## A trap in check 2

A bare `brentq` raises a `ValueError` here too, with the message `f(a) and f(b) must have different signs`. So a test that asks only for a `ValueError` passes even if the function never looks at the bound. Ask for a message that contains the words `no-arbitrage range`, and test for them:

```python
with pytest.raises(ValueError, match="no-arbitrage range"):
    my_card.my_implied_vol(4.00, 100, 100, 1, 0.05, "call")
```

`pytest.raises` passes when the indented line raises that error, with a message that contains those words, and fails when it does not.

## Limits to put in your specification

- It may import `black_scholes` from `black_scholes.py` and `brentq` from SciPy.
- It must not import or call the course's `implied_volatility`. That would pass every test and do none of the work.
