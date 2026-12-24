"""Capstone tests, written before the function. Run from the repository folder with:
python3 -m pytest ai_session/capstone/test_my_card.py

Write one test for each check on your card. Call the function through its module,
for example my_card.my_implied_vol(...). You will not need every import below.
"""

import numpy as np
import pytest

import my_card
from binomial import binomial_price
from black_scholes import black_scholes, implied_volatility
from monte_carlo import monte_carlo_estimate, simulate_gbm_paths


def test_check_1():
    pytest.fail("check 1 has not been written yet")


def test_check_2():
    pytest.fail("check 2 has not been written yet")


def test_check_3():
    pytest.fail("check 3 has not been written yet")
