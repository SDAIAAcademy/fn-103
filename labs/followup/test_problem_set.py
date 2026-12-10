"""Automatic check of the follow-up problem set. From labs/:  uv run pytest followup -q

The trainer checks the reference answers with FN103_PROBLEM_SET=problem_set_solution.
"""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solutions")]
P = importlib.import_module(os.environ.get("FN103_PROBLEM_SET", "problem_set"))

RNG = np.random.default_rng(103)


def test_item_01_cosine():
    assert P.item_01_cosine(np.array([2.0, 2, 1]), np.array([4.0, 4, 2])) == pytest.approx(1.0)
    assert P.item_01_cosine(np.array([2.0, 2, 1]), np.array([2.0, -1, 2])) == pytest.approx(4 / 9)
    assert P.item_01_cosine(np.array([1.0, 0]), np.array([0.0, 5])) == pytest.approx(0.0)


def test_item_02_product_shape():
    assert tuple(P.item_02_product_shape((40, 8), (8, 3))) == (40, 3)
    assert tuple(P.item_02_product_shape((8, 40), (40, 8))) == (8, 8)
    assert P.item_02_product_shape((2, 2), (240, 2)) is None


def test_item_03_redundant_columns():
    A = RNG.random((50, 4))
    M = np.column_stack([A, A[:, 0] - A[:, 1], 3 * A[:, 2]])
    assert P.item_03_redundant_columns(M) == 2
    assert P.item_03_redundant_columns(A) == 0


def test_item_04_line_fit():
    w0, w1 = P.item_04_line_fit(np.array([6.0, 8, 10, 12]), np.array([27.0, 36, 50, 64]))
    assert (w0, w1) == pytest.approx((-12.0, 6.25))


def test_item_05_first_share():
    Z = np.array([[2.0, 2], [-2, -2], [1, -1], [-1, 1]])
    assert P.item_05_first_share(Z) == pytest.approx(0.8)
    assert P.item_05_first_share(np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]])) == pytest.approx(0.5)


def test_item_06_central_difference():
    assert P.item_06_central_difference(lambda q: 2 + 1.5 * q ** 2, 3.0, 0.1) == pytest.approx(9.0)
    assert P.item_06_central_difference(lambda q: q ** 3, 2.0, 0.1) == pytest.approx(12.01)


def test_item_07_gradient():
    da, db = P.item_07_gradient(2.0, 1.5, np.array([3.0]), np.array([20.0]))
    assert (da, db) == pytest.approx((-9.0, -81.0))
    da, db = P.item_07_gradient(2.0, 1.5, np.array([3.0, 4.0]), np.array([20.0, 30.0]))
    assert (da, db) == pytest.approx((-8.5, -104.5))


def test_item_08_descent():
    assert P.item_08_descent(0.0, 0.1, 2) == pytest.approx(1.08)
    assert P.item_08_descent(0.0, 0.5, 1) == pytest.approx(3.0)
    assert P.item_08_descent(0.0, 1.1, 2) == pytest.approx(-1.32)


def test_item_09_penalised_minimiser():
    assert P.item_09_penalised_minimiser(3.0, 0.5) == pytest.approx(2.0)
    assert P.item_09_penalised_minimiser(3.0, 2.0) == pytest.approx(1.0)
    assert P.item_09_penalised_minimiser(10.0, 0.0) == pytest.approx(10.0)


def test_item_10_bayes():
    assert P.item_10_bayes(0.95, 0.04, 0.01) == pytest.approx(95 / 491)
    assert P.item_10_bayes(0.90, 0.10, 0.01) == pytest.approx(9 / 108)


def test_item_11_expectation_variance():
    mean, var = P.item_11_expectation_variance(np.array([2.0, 6, 12]), np.array([0.5, 0.3, 0.2]))
    assert (mean, var) == pytest.approx((5.2, 14.56))


def test_item_12_estimate():
    x = np.array([108.0, 94, 134, 100, 118])
    mean, se = P.item_12_estimate(x)
    assert mean == pytest.approx(110.8)
    assert se == pytest.approx(np.std(x, ddof=1) / np.sqrt(5))
