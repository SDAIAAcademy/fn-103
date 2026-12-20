"""FN-103 follow-up problem set: twelve items. Five on vectors and structure,
four on gradients, three on probability and simulation.

Do each item by hand first, on small numbers of your own, then write the function. Check yourself with

    uv run pytest followup -q          (from labs/)

Every test names the item it checks. When all twelve pass, fill in EXPLANATIONS at the bottom, one sentence
per item in your own words, and send this file to your tutor: the tests check the code, the tutor reads the
sentences. NumPy only; no other library.
"""

import numpy as np


# ---------------------------------------------------------------- vectors and structure

def item_01_cosine(a, b):
    """The cosine of the angle between two vectors of the same length."""
    raise NotImplementedError


def item_02_product_shape(shape_a, shape_b):
    """The shape of A @ B for two matrices given by their shapes, such as (40, 8) and (8, 3).
    Return a tuple, or None when the product cannot be formed."""
    raise NotImplementedError


def item_03_redundant_columns(M):
    """How many columns of the matrix M could be dropped without losing information."""
    raise NotImplementedError


def item_04_line_fit(x, y):
    """Fit y ≈ w0 + w1 x by the normal equations. Return (w0, w1)."""
    raise NotImplementedError


def item_05_first_share(Z):
    """Z has one row per case and mean-zero columns. Return the share of the total variance that lies
    along the first principal component, a number between 0 and 1."""
    raise NotImplementedError


# ---------------------------------------------------------------- gradients

def item_06_central_difference(f, x, h):
    """The central-difference estimate of the derivative of f at x with step h."""
    raise NotImplementedError


def item_07_gradient(a, b, q, y):
    """The loss is the mean over the days of (a + b * q**2 - y)**2, for arrays q and y.
    Return its two partial derivatives as (dL_da, dL_db)."""
    raise NotImplementedError


def item_08_descent(start, rate, steps):
    """Gradient descent on L(w) = (w - 3)**2 from `start`. Return w after `steps` steps."""
    raise NotImplementedError


def item_09_penalised_minimiser(target, lam):
    """The w that minimises (w - target)**2 + lam * w**2."""
    raise NotImplementedError


# ---------------------------------------------------------------- probability and simulation

def item_10_bayes(detection, false_alarm, base_rate):
    """P(fault | alarm) from P(alarm | fault), P(alarm | no fault) and P(fault)."""
    raise NotImplementedError


def item_11_expectation_variance(values, probabilities):
    """The expectation and the variance of a quantity that takes `values` with `probabilities`.
    Return (expectation, variance)."""
    raise NotImplementedError


def item_12_estimate(samples):
    """A Monte Carlo estimate from an array of simulated values: return (mean, standard error),
    with the standard deviation computed with ddof=1."""
    raise NotImplementedError


# One sentence per item, in your own words: what the function computes and how you checked it by hand.
EXPLANATIONS = {
    1: "", 2: "", 3: "", 4: "", 5: "", 6: "", 7: "", 8: "", 9: "", 10: "", 11: "", 12: "",
}
