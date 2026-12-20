# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 2.2 · Two flow meters that agree too well
#
# Day 2 · Session 2 (When least squares misbehaves) · 25 min.
#
# The plant measures its flow with two meters, A and B, that agree to a fraction of a percent. Someone put both into the energy fit "to use all the data". You solve a nearly singular system by hand, then fit on two halves of the 90 days and watch the coefficients swing while the prediction stays put.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/daily.csv`: the two flow meters `ft_a` and `ft_b`, and energy, for 90 days. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: one system, two right-hand sides, two very different answers (6')
# - [ ] 2 · Fit on the two meters, first half and second half (7')
# - [ ] 3 · Record the swing of each coefficient and of their sum (4')
# - [ ] 4 · The condition number, and what squaring it costs (5')
# - [ ] 5 · Floating point: three sums that are not what they seem (3')
# - [ ] ✱ Stretch · Fit on the average and the difference of the two meters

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
# ## 1 · By hand: one system, two right-hand sides (6')
#
# ```
#   w1 +      w2 = 2
#   w1 + 1.01 w2 = 2.01
# ```
#
# 1. Solve it (subtract the first equation from the second).
# 2. Now a measurement changes by 0.01: the second right-hand side becomes **2.02**. Solve again.
#
# ✏️ **Exercise** · Keys `w1_a`, `w2_a` (first system), `w1_b`, `w2_b` (second), and `sum_b` = w1 + w2 of the
# second.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"w1_a": 1, "w2_a": 1, "w1_b": 0, "w2_b": 2, "sum_b": 2}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
A = np.array([[1.0, 1.0], [1.0, 1.01]])
wa = np.linalg.solve(A, [2.0, 2.01])
wb = np.linalg.solve(A, [2.0, 2.02])
U.hand_check(hand, {"w1_a": wa[0], "w2_a": wa[1], "w1_b": wb[0], "w2_b": wb[1], "sum_b": wb.sum()}, tol=1e-6)

# %% [markdown]
# **Look at.** A change of half a percent in one number moved the answer from (1, 1) to (0, 2). The two
# equations are almost the same equation: they pin down w1 + w2 = 2 firmly and say almost nothing about how
# to split it.

# %% [markdown]
# ## 2 · Fit on the two meters, on each half of the data (7')
#
# ✏️ **Exercise** · Write `fit_two_meters(d, rows)`. Build a design matrix with three columns (ones,
# `d["ft_a"][rows]`, `d["ft_b"][rows]`), take `d["energy"][rows]` as `y`, and return the least-squares
# coefficients from `np.linalg.lstsq(X, y, rcond=None)[0]`.

# %%
d = U.daily()
first, second = slice(0, 45), slice(45, 90)
print(f"the two meters differ by {np.abs(d['ft_a'] - d['ft_b']).mean():.3f} on average, on flows near 10;",
      f"their correlation is {np.corrcoef(d['ft_a'], d['ft_b'])[0, 1]:.5f}")


def fit_two_meters(d, rows):
    # BEGIN SOLUTION
    X = np.column_stack([np.ones(len(d["ft_a"][rows])), d["ft_a"][rows], d["ft_b"][rows]])
    return np.linalg.lstsq(X, d["energy"][rows], rcond=None)[0]
    # END SOLUTION


# %%
try:
    c1, c2 = fit_two_meters(d, first), fit_two_meters(d, second)
except NotImplementedError:
    c1, c2 = U.reference("d2_2", "c1"), U.reference("d2_2", "c2")
U.keep("d2_2", "c1", c1), U.keep("d2_2", "c2", c2)
U.table(["fit on", "intercept", "meter A", "meter B", "A + B"],
        [["days 1 to 45", c1[0], c1[1], c1[2], c1[1] + c1[2]], ["days 46 to 90", c2[0], c2[1], c2[2], c2[1] + c2[2]]], fmt="{:.2f}")
U.check(np.sign(c1[1]) != np.sign(c2[1]), "the coefficient of meter A changes sign between the two halves")

# %% [markdown]
# ## 3 · Record the swing (4')
#
# ✏️ **Exercise** · Write `swing(c1, c2)`: return a dictionary with the keys `meter_a`, `meter_b` and `sum`:
# the change from the first fit to the second of the coefficient of meter A, of meter B, and of their sum.

# %%
def swing(c1, c2):
    # BEGIN SOLUTION
    return {"meter_a": c2[1] - c1[1], "meter_b": c2[2] - c1[2], "sum": (c2[1] + c2[2]) - (c1[1] + c1[2])}
    # END SOLUTION


# %%
try:
    s = swing(c1, c2)
except NotImplementedError:
    s = U.reference("d2_2", "swing")
U.keep("d2_2", "swing", s)
print({k: round(float(v), 2) for k, v in s.items()})
U.check(abs(s["meter_a"]) > 10 * abs(s["sum"]) and abs(s["meter_b"]) > 10 * abs(s["sum"]),
        "each coefficient swings more than ten times as far as their sum")
day = np.array([1.0, 10.0, 10.0])   # a day on which both meters read 10
p1, p2 = day @ c1, day @ c2
U.keep("d2_2", "predictions", [p1, p2])
print(f"predicted energy at a flow of 10: {p1:.2f} MWh from the first fit, {p2:.2f} from the second")
U.check(abs(p1 - p2) < 1.5, "the two fits predict almost the same energy")

# %% [markdown]
# **Look at.** The same picture as step 1. The data fix the *sum* of the two coefficients (about 7, the slope
# of lab 2.1) and the prediction. How the 7 is split between two meters that say the same thing is decided
# by noise. A report that says "meter B drives energy use, meter A reduces it" would be reading noise.

# %% [markdown]
# ## 4 · The condition number (5')
#
# The **condition number** of a matrix says by how much a small relative change in the data can be
# magnified in the solution. Near 1 is safe. `np.linalg.cond(X)` computes it.
#
# ✏️ **Exercise** · Write `conditions(X)`: return the pair `(np.linalg.cond(X), np.linalg.cond(X.T @ X))`.

# %%
def conditions(X):
    # BEGIN SOLUTION
    return float(np.linalg.cond(X)), float(np.linalg.cond(X.T @ X))
    # END SOLUTION


# %%
scale = lambda v: (v - v.mean()) / v.std()
X_two = np.column_stack([np.ones(90), scale(d["ft_a"]), scale(d["ft_b"])])
X_one = np.column_stack([np.ones(90), scale(d["flow"])])
try:
    k_two, k_two_sq = conditions(X_two)
    k_one, k_one_sq = conditions(X_one)
except NotImplementedError:
    k_two, k_two_sq, k_one, k_one_sq = U.reference("d2_2", "conds")
U.keep("d2_2", "conds", [k_two, k_two_sq, k_one, k_one_sq])
U.table(["inputs (scaled)", "cond(X)", "cond(X.T @ X)"], [["one flow", k_one, k_one_sq], ["two meters", k_two, k_two_sq]], fmt="{:.1f}")
U.check(k_one < 1.5 and k_two > 100, "one input: near 1. Two near-copies: in the hundreds")
U.check(abs(k_two_sq / k_two ** 2 - 1) < 1e-3, "forming X.T @ X squares the condition number")

# %% [markdown]
# **Look at.** The normal equations work on `X.T @ X`, whose condition number is the square of that of `X`.
# With well-behaved inputs that costs nothing. With near-copies it doubles the digits lost: here about four
# of the 16 a float has, against about two with `X` itself. Library routines such as `np.linalg.lstsq` avoid forming `X.T @ X` for that reason. The cure for the
# swing itself is not numerical: drop one meter, or average the two.

# %% [markdown]
# ## 5 · Floating point: three sums that are not what they seem (3')

# %%
print("0.1 + 0.2 == 0.3        ->", 0.1 + 0.2 == 0.3, "   (0.1 + 0.2 is", repr(0.1 + 0.2) + ")")
print("(1e16 + 1) - 1e16       ->", (1e16 + 1) - 1e16)
print("1 + 1e-16 == 1          ->", 1 + 1e-16 == 1)
print("smallest step above 1   ->", np.finfo(float).eps)
print("the safe comparison     ->", np.isclose(0.1 + 0.2, 0.3))
U.check((0.1 + 0.2 != 0.3) and np.isclose(0.1 + 0.2, 0.3), "compare floats with a tolerance, never with ==")

# %% [markdown]
# ## ✱ Stretch · The average and the difference
#
# Replace the two meters by two new inputs: their average `(ft_a + ft_b) / 2` and their difference
# `ft_a - ft_b`. Fit on each half again. Which coefficient is stable now, and what does the other one mean?

# %%
def stretch():
    # BEGIN SOLUTION
    for rows in (first, second):
        avg = (d["ft_a"][rows] + d["ft_b"][rows]) / 2
        dif = d["ft_a"][rows] - d["ft_b"][rows]
        X = np.column_stack([np.ones(len(avg)), avg, dif])
        print(np.round(np.linalg.lstsq(X, d["energy"][rows], rcond=None)[0], 2))
    # The coefficient of the average is stable near 7. The coefficient of the difference still swings:
    # the difference of the meters is noise, and its coefficient says nothing.
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. Two inputs have a correlation of 0.99996. What do the data determine well, and what badly?
#    <details><summary>Answer</summary>Well: the sum of the two coefficients, and the predictions. Badly: each coefficient on its own.</details>
# 2. A fit has `cond(X)` of 1,000. What is the condition number of `X.T @ X`?
#    <details><summary>Answer</summary>About 1,000,000: the square.</details>
# 3. Why is `0.1 + 0.2 == 0.3` false?
#    <details><summary>Answer</summary>None of the three has an exact binary form. Each is stored as the nearest float, and the tiny errors do not cancel.</details>
#
# ## Carry forward
#
# Lab 3.4 comes back to these two meters with a different cure: a penalty on the size of the coefficients.
