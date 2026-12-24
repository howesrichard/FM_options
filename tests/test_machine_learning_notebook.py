"""Check the headline numbers of notebook 9 (9_machine_learning_prices_an_option.ipynb).

Run from the repository root with: python3 -m pytest

The notebook's own code cells are run here, in order, so that this test cannot drift
away from what participants see. Training a network gives slightly different numbers on
different computers, so the tolerances are wide enough for that and tight enough to
notice a change in what the notebook teaches. This file takes a few seconds.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest

pytest.importorskip("sklearn", reason="scikit-learn is not installed")

NOTEBOOK = Path(__file__).resolve().parent.parent / "9_machine_learning_prices_an_option.ipynb"
PART_B = "# Part B: Going further (after class)"


@pytest.fixture(scope="module")
def notebook_names():
    """Run Part A of the notebook and return the names it defines."""
    matplotlib.use("Agg")   # draw the charts in memory, without a window
    names = {"display": print}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if source.startswith(PART_B):
            return names
        if cell["cell_type"] == "code":
            exec(source, names)
    raise AssertionError(f'no cell starts with "{PART_B}"')


def test_the_answers_are_black_scholes_prices(notebook_names):
    S, K, T, sigma = notebook_names["X_train"][0]
    price, _ = notebook_names["black_scholes_call"](S, K, T, notebook_names["r"], sigma)
    assert notebook_names["y_train"][0] == pytest.approx(price, abs=1e-10)
    assert price == pytest.approx(19.8756, abs=1e-4)


def test_the_straight_line_gives_negative_prices(notebook_names):
    assert (notebook_names["line_predictions"] < 0).mean() == pytest.approx(0.140, abs=0.001)


def test_the_network_prices_new_options_to_a_few_cents(notebook_names):
    assert notebook_names["n_parameters"] == 1249
    assert notebook_names["test_errors"].mean() == pytest.approx(0.0589, abs=0.02)


def test_the_network_overfits_the_noisy_quotes(notebook_names):
    quote_errors, true_errors = notebook_names["quote_errors"], notebook_names["true_errors"]
    assert quote_errors == sorted(quote_errors, reverse=True)
    assert quote_errors[-1] < 0.1
    assert notebook_names["training_steps"][int(np.argmin(true_errors))] == 100
    assert true_errors[-1] > 1.5 * min(true_errors)


def test_the_network_breaks_the_lower_bound_outside_its_range(notebook_names):
    network_price = notebook_names["network"].predict([[200, 100, 1.0, 0.20]])[0]
    assert network_price == pytest.approx(83.46, abs=2)
    assert network_price < 200 - 100 * np.exp(-0.05)


def test_the_two_networks_miss_parity(notebook_names):
    assert notebook_names["network_gap"].mean() == pytest.approx(0.0802, abs=0.03)
    assert notebook_names["formula_gap"].max() < 1e-10
