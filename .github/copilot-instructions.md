# Conventions for this repository

- Interest rates are continuously compounded annual rates, written as decimals: 0.05 is 5%.
- `black_scholes_call` returns two values, `(price, delta)`. Do not change it.
- Every function that draws random numbers takes an explicit `rng` argument, made with `np.random.default_rng(seed)`.
- Do not add a new library. Use what is already in `requirements.txt`.
