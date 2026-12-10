"""Reference answers of the follow-up problem set, for the tutor. From labs/:

    FN103_PROBLEM_SET=problem_set_solution uv run pytest followup -q
"""

import numpy as np


def item_01_cosine(a, b):
    return (a @ b) / (np.sqrt(a @ a) * np.sqrt(b @ b))


def item_02_product_shape(shape_a, shape_b):
    return (shape_a[0], shape_b[1]) if shape_a[1] == shape_b[0] else None


def item_03_redundant_columns(M):
    return M.shape[1] - int(np.linalg.matrix_rank(M))


def item_04_line_fit(x, y):
    X = np.column_stack([np.ones(len(x)), x])
    w = np.linalg.solve(X.T @ X, X.T @ y)
    return float(w[0]), float(w[1])


def item_05_first_share(Z):
    values = np.linalg.eigvalsh(Z.T @ Z / (len(Z) - 1))
    return float(values.max() / values.sum())


def item_06_central_difference(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def item_07_gradient(a, b, q, y):
    r = a + b * q ** 2 - y
    return float(2 * r.mean()), float(2 * (r * q ** 2).mean())


def item_08_descent(start, rate, steps):
    w = start
    for _ in range(steps):
        w = w - rate * 2 * (w - 3)
    return w


def item_09_penalised_minimiser(target, lam):
    return target / (1 + lam)


def item_10_bayes(detection, false_alarm, base_rate):
    hit = detection * base_rate
    return hit / (hit + false_alarm * (1 - base_rate))


def item_11_expectation_variance(values, probabilities):
    mean = values @ probabilities
    return float(mean), float(values ** 2 @ probabilities - mean ** 2)


def item_12_estimate(samples):
    return float(samples.mean()), float(np.std(samples, ddof=1) / np.sqrt(len(samples)))
