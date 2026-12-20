# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9", "sympy>=1.13"]
# ///
# %% [markdown]
# # Lab 3.1 · Analytic against finite-difference derivatives
#
# Day 3 · Session 1 (Derivatives as local slopes) · 25 min.
#
# Day 2 ended with a curve: the plant's energy grows with the square of its flow. The derivative of that curve answers the plant manager's question exactly: what does one more unit of flow cost, at this flow? You differentiate by hand, then let the computer estimate the same slope with finite differences and find out why the step must be neither large nor tiny.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** The energy model E(q) = a + b q², with numbers given in the lab, and `data/daily.csv`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: the derivative at one point and two forward differences (6')
# - [ ] 2 · The analytic derivative and a forward difference in code (5')
# - [ ] 3 · Five step sizes: the error table (6')
# - [ ] 4 · The central difference, and why it is better (5')
# - [ ] 5 · Partial derivatives of the loss by finite differences (3')
# - [ ] ✱ Stretch · Check your hand derivative with a symbolic algebra system

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/fn-103.git"
    if not Path("/content/fn-103").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/fn-103"], check=True)
    os.chdir("/content/fn-103/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("plant.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import numpy as np
import plant as U

np.set_printoptions(precision=4, suppress=True)
print("mode:", U.MODE)

# %% [markdown]
# ## 1 · By hand: a derivative and two forward differences (6')
#
# A small model: E(q) = 2 + 1.5 q².
#
# 1. The derivative of q² is 2q, a constant drops out, and a factor stays. Write E'(q), then compute E'(3).
# 2. A **forward difference** estimates the slope from two nearby points: (E(q + h) - E(q)) / h. Compute it at
#    q = 3 with h = 1, then with h = 0.1.
#
# ✏️ **Exercise** · Keys `slope_at_3`, `forward_h1`, `forward_h01`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"slope_at_3": 9, "forward_h1": 10.5, "forward_h01": 9.15}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
small = lambda q: 2 + 1.5 * q ** 2
U.hand_check(hand, {"slope_at_3": 2 * 1.5 * 3, "forward_h1": (small(4) - small(3)) / 1,
                    "forward_h01": (small(3.1) - small(3)) / 0.1}, tol=0.005)

# %% [markdown]
# **Look at.** With h = 1 the estimate is off by 1.5, with h = 0.1 by 0.15: ten times smaller step, ten times
# smaller error. So should h be as small as possible? Step 3 answers.

# %% [markdown]
# ## 2 · The analytic derivative and a forward difference in code (5')
#
# The plant's curve, with rounded numbers: E(q) = 14 + 0.35 q², q in thousand cubic metres a day, E in MWh.
#
# ✏️ **Exercise** · Write `E_prime(q)`, the derivative you would write by hand, and `forward(f, q, h)`, the
# forward difference of any function `f`.

# %%
A_TRUE, B_TRUE = 14.0, 0.35


def E(q):
    return A_TRUE + B_TRUE * q ** 2


def E_prime(q):
    # BEGIN SOLUTION
    return 2 * B_TRUE * q
    # END SOLUTION


def forward(f, q, h):
    # BEGIN SOLUTION
    return (f(q + h) - f(q)) / h
    # END SOLUTION


# %%
Q0 = 10.0
try:
    exact, estimate = float(E_prime(Q0)), float(forward(E, Q0, 0.1))
except NotImplementedError:
    exact, estimate = U.reference("d3_1", "exact"), U.reference("d3_1", "estimate")
U.keep("d3_1", "exact", exact), U.keep("d3_1", "estimate", estimate)
print(f"at a flow of {Q0:g}: exact slope {exact:.4f} MWh per thousand m³, forward difference with h = 0.1: {estimate:.4f}")
U.check(abs(exact - 7.0) < 1e-12, "E'(10) = 7: at this flow, one more thousand cubic metres costs 7 MWh")
U.check(abs(estimate - 7.035) < 1e-9, "the forward difference with h = 0.1 gives 7.035")

# %% [markdown]
# ## 3 · Five step sizes: the error table (6')
#
# ✏️ **Exercise** · Write `forward_errors(steps)`: for each `h` in `steps`, the absolute error
# `abs(forward(E, Q0, h) - E_prime(Q0))`. Return a list.

# %%
STEPS = [1e-1, 1e-3, 1e-5, 1e-8, 1e-11]


def forward_errors(steps):
    # BEGIN SOLUTION
    return [abs(forward(E, Q0, h) - E_prime(Q0)) for h in steps]
    # END SOLUTION


# %%
try:
    err_f = forward_errors(STEPS)
except NotImplementedError:
    err_f = U.reference("d3_1", "err_f")
U.keep("d3_1", "err_f", err_f)
U.table(["step h", "error of the forward difference"], [[h, e] for h, e in zip(STEPS, err_f)], fmt="{:.1e}")
best = STEPS[int(np.argmin(err_f))]
print("smallest error at h =", best)
U.check(err_f[0] > err_f[1] > err_f[2] or err_f[0] > err_f[1] > err_f[3], "from 0.1 down, a smaller step first gives a smaller error")
U.check(err_f[4] > err_f[3], "at h = 1e-11 the error is larger again")

# %% [markdown]
# **Look at.** Two errors pull in opposite directions.
#
# - **Truncation**: the curve bends between q and q + h, so a large step measures a chord, not the slope.
#   This error shrinks with h.
# - **Rounding**: E(q + h) and E(q) agree in almost all of their 16 digits when h is tiny. Their difference
#   keeps only the last few digits, and dividing by a tiny h blows the rounding up. This error grows as h
#   shrinks.
#
# The best step sits between the two: 1e-8 among these five, and near 1e-7 if you try the steps between.

# %% [markdown]
# ## 4 · The central difference (5')
#
# Look both ways: (f(q + h) - f(q - h)) / (2h). The bend of the curve to the right and to the left cancels.
#
# ✏️ **Exercise** · Write `central(f, q, h)`.

# %%
def central(f, q, h):
    # BEGIN SOLUTION
    return (f(q + h) - f(q - h)) / (2 * h)
    # END SOLUTION


# %%
try:
    err_c = [abs(central(E, Q0, h) - exact) for h in STEPS]
    cube_c = abs(central(lambda q: q ** 3, 2.0, 0.1) - 12.0)
    cube_f = abs(((2.1) ** 3 - 8.0) / 0.1 - 12.0)
except NotImplementedError:
    err_c, cube_c, cube_f = U.reference("d3_1", "err_c"), U.reference("d3_1", "cube_c"), U.reference("d3_1", "cube_f")
U.keep("d3_1", "err_c", err_c), U.keep("d3_1", "cube_c", cube_c), U.keep("d3_1", "cube_f", cube_f)
U.table(["step h", "forward", "central"], [[h, f, c] for h, f, c in zip(STEPS, err_f, err_c)], fmt="{:.1e}")
print(f"on q cubed at q = 2 with h = 0.1: forward error {cube_f:.3f}, central error {cube_c:.3f}")
U.check(err_c[0] < 1e-9, "on a parabola the central difference is exact up to rounding, even with h = 0.1")
U.check(cube_c < cube_f / 10, "on a cubic it is not exact, but far better than the forward difference")
U.check(err_c[4] > err_c[1], "rounding still ruins it at h = 1e-11")

# %% [markdown]
# ## 5 · Partial derivatives of the loss (3')
#
# The next question is not "how does energy change with flow" but "how does the **error of the model**
# change with its two parameters". The loss L(a, b) is the mean squared difference between a + b q² and the
# measured energy. It has two slopes: one when only `a` moves (the **partial derivative** with respect to
# a), one when only `b` moves. Together they form the **gradient**.

# %%
d = U.daily()
q, y = d["flow"], d["energy"]


def loss(a, b):
    return ((a + b * q ** 2 - y) ** 2).mean()


a0, b0, h = 10.0, 0.30, 1e-5
dL_da = (loss(a0 + h, b0) - loss(a0 - h, b0)) / (2 * h)      # move a only
dL_db = (loss(a0, b0 + h) - loss(a0, b0 - h)) / (2 * h)      # move b only
r = a0 + b0 * q ** 2 - y
print(f"loss at (a, b) = ({a0:g}, {b0:g}): {loss(a0, b0):.2f}")
print(f"by central differences: dL/da = {dL_da:.4f}, dL/db = {dL_db:.2f}")
print(f"by the formulas:        dL/da = {2 * r.mean():.4f}, dL/db = {2 * (r * q ** 2).mean():.2f}")
U.keep("d3_1", "partials", [dL_da, dL_db])
U.check(abs(dL_da - 2 * r.mean()) < 1e-5 and abs(dL_db - 2 * (r * q ** 2).mean()) < 1e-3,
        "the two finite-difference partials match the formulas of lab 3.2")
U.check(dL_da < 0 and dL_db < 0, "both are negative: raising a or b lowers the loss from here")

# %% [markdown]
# ## ✱ Stretch · Check your hand derivative with symbolic algebra
#
# SymPy differentiates formulas, not numbers. Use `sp.symbols`, `sp.diff` and `.subs` to get the derivative
# of 2 + 1.5 q² and its value at q = 3, then the two partial derivatives of (a + b q² - E)² with respect to a
# and b.

# %%
def stretch():
    # BEGIN SOLUTION
    import sympy as sp
    qs, a, b, Es = sp.symbols("q a b E")
    f = 2 + sp.Rational(3, 2) * qs ** 2
    print("derivative:", sp.diff(f, qs), "| at q = 3:", sp.diff(f, qs).subs(qs, 3))
    L = (a + b * qs ** 2 - Es) ** 2
    print("dL/da =", sp.factor(sp.diff(L, a)), "| dL/db =", sp.factor(sp.diff(L, b)))
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. E'(10) = 7. Say it in a sentence the plant manager can use.
#    <details><summary>Answer</summary>At a flow of 10 thousand cubic metres a day, one more thousand costs about 7 MWh. At a higher flow it costs more, because the slope 0.7 q grows with q.</details>
# 2. Why is h = 1e-11 worse than h = 1e-8?
#    <details><summary>Answer</summary>The two function values agree in almost all their digits; the subtraction keeps only rounding noise, and dividing by a tiny h magnifies it.</details>
# 3. What is a partial derivative?
#    <details><summary>Answer</summary>The slope of a function of several inputs when one input moves and the others are held still.</details>
#
# ## Carry forward
#
# Finite differences are the check you will use in lab 3.2 and in the capstone: whenever you compute a
# gradient another way, compare it with a central difference.
