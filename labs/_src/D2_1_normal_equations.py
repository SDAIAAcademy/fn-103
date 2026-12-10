# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 2.1 · Energy against flow by the normal equations
#
# Day 2 · Session 1 (Projection and least squares) · 25 min.
#
# The plant manager wants a rule of thumb: how much energy does the plant use per extra thousand cubic metres of water? You fit a line through four days by hand with the normal equations, then through 90 days in code, check that the leftovers are orthogonal to the inputs, and look at what the line misses.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/daily.csv`: 90 days of plant flow (thousand cubic metres) and energy (MWh). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: the normal equations for four points (8')
# - [ ] 2 · The design matrix and the normal equations in code (6')
# - [ ] 3 · Residuals: orthogonal to the ones column and to flow (5')
# - [ ] 4 · Look at the residuals against flow: what the line misses (6')
# - [ ] ✱ Stretch · Add a squared-flow column and fit again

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
    while not Path("marjan.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import numpy as np
import marjan as U

np.set_printoptions(precision=4, suppress=True)
print("mode:", U.MODE)

# %% [markdown]
# ## 1 · By hand: a line through four days (8')
#
# | Day | flow q | energy E |
# |---|---|---|
# | 1 | 6 | 27 |
# | 2 | 8 | 36 |
# | 3 | 10 | 50 |
# | 4 | 12 | 64 |
#
# The line E ≈ w0 + w1 q that leaves the smallest sum of squared leftovers solves the **normal equations**:
#
# ```
#   n  × w0 + Σq  × w1 = ΣE
#   Σq × w0 + Σq² × w1 = ΣqE
# ```
#
# 1. Compute n, Σq, Σq², ΣE and ΣqE.
# 2. Solve the two equations for the slope w1 and the intercept w0 (eliminate w0).
# 3. Compute the four leftovers r = E - (w0 + w1 q), then Σr and Σ(q × r).
#
# ✏️ **Exercise** · Keys `sum_q`, `sum_q2`, `sum_E`, `sum_qE`, `slope`, `intercept`, `r1`, `r2`, `r3`, `r4`,
# `sum_r`, `sum_qr`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"sum_q": 36, "sum_q2": 344, "sum_E": 177, "sum_qE": 1718, "slope": 6.25, "intercept": -12,
            "r1": 1.5, "r2": -2, "r3": -0.5, "r4": 1, "sum_r": 0, "sum_qr": 0}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None

# %% [markdown]
# ## 2 · The design matrix and the normal equations in code (6')
#
# Stack a column of ones beside the flow: the **design matrix** `X`, of shape (n, 2). Then the two normal
# equations of step 1 are one matrix equation:
#
# ```
# (X.T @ X) w = X.T @ y
# ```
#
# `X.T @ X` is the 2 by 2 table [[n, Σq], [Σq, Σq²]] and `X.T @ y` is [ΣE, ΣqE]: exactly your sums.
# `np.linalg.solve(A, b)` solves `A w = b`.
#
# ✏️ **Exercise** · Write `normal_equations(X, y)`: return the solution `w` of the equation above.

# %%
def normal_equations(X, y):
    # BEGIN SOLUTION
    return np.linalg.solve(X.T @ X, X.T @ y)
    # END SOLUTION


# %%
q4 = np.array([6.0, 8, 10, 12])
E4 = np.array([27.0, 36, 50, 64])
X4 = np.column_stack([np.ones(4), q4])
try:
    w4 = normal_equations(X4, E4)
except NotImplementedError:
    w4 = U.reference("d2_1", "w4")
U.keep("d2_1", "w4", w4)
r4 = E4 - X4 @ w4
print("X4.T @ X4 =\n", X4.T @ X4, "\nX4.T @ E4 =", X4.T @ E4)
U.hand_check(hand, {"sum_q": q4.sum(), "sum_q2": (q4 ** 2).sum(), "sum_E": E4.sum(), "sum_qE": q4 @ E4,
                    "slope": w4[1], "intercept": w4[0], "r1": r4[0], "r2": r4[1], "r3": r4[2], "r4": r4[3],
                    "sum_r": r4.sum(), "sum_qr": q4 @ r4}, tol=0.01)

# %%
# The same function on the plant's 90 days
d = U.daily()
X = np.column_stack([np.ones(len(d["flow"])), d["flow"]])
y = d["energy"]
try:
    w = normal_equations(X, y)
except NotImplementedError:
    w = U.reference("d2_1", "w")
U.keep("d2_1", "w", w)
print(f"90 days: energy ≈ {w[0]:.2f} + {w[1]:.3f} × flow")
U.check(np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0]), "the normal equations agree with the library's least-squares routine")
print(f"For the plant manager: each extra thousand cubic metres a day costs about {w[1]:.1f} MWh, over the range of these 90 days.")

# %% [markdown]
# ## 3 · The leftovers are orthogonal to the inputs (5')
#
# The leftovers (**residuals**) are `r = y - X @ w`. Step 1 found Σr = 0 and Σ(q × r) = 0. In matrix words:
# `X.T @ r` is the zero vector. The residual vector is at a right angle to every column of `X`: nothing the
# inputs could still explain is left in it. That is what "best fit" means.
#
# ✏️ **Exercise** · Write `orthogonality(X, y, w)`: return `X.T @ r`, a vector with one entry per column.

# %%
def orthogonality(X, y, w):
    # BEGIN SOLUTION
    r = y - X @ w
    return X.T @ r
    # END SOLUTION


# %%
try:
    o = orthogonality(X, y, w)
except NotImplementedError:
    o = U.reference("d2_1", "o")
U.keep("d2_1", "o", o)
r = y - X @ w
print("X.T @ r =", o, "  (the sums behind it are of size", f"{np.abs(X.T @ y).max():.0f})")
TOL = 1e-8
U.check(np.abs(o).max() < TOL * np.abs(X.T @ y).max(), f"both entries are zero within a relative tolerance of {TOL}")
worse = w + np.array([0.0, 0.1])
print("with the slope moved by 0.1:", X.T @ (y - X @ worse), "and the sum of squares rises from",
      f"{r @ r:.1f} to {(y - X @ worse) @ (y - X @ worse):.1f}")

# %% [markdown]
# ## 4 · Look at the residuals: what the line misses (6')
#
# Orthogonal does not mean patternless. Sort the days by flow and look at the residuals.

# %%
plt = U.plt()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
order = np.argsort(d["flow"])
ax[0].scatter(d["flow"], y, s=14)
ax[0].plot(d["flow"][order], (X @ w)[order], color="tab:red")
ax[0].set(xlabel="flow, thousand m³ a day", ylabel="energy, MWh", title="The fitted line")
ax[1].scatter(d["flow"], r, s=14)
ax[1].axhline(0, color="grey")
ax[1].set(xlabel="flow, thousand m³ a day", ylabel="residual, MWh", title="Residuals against flow")
plt.show()

thirds = np.array_split(order, 3)
means = [float(r[t].mean()) for t in thirds]
U.keep("d2_1", "third_means", means)
print("mean residual on the low, middle and high third of the flows:", np.round(means, 2))
U.check(means[0] > 0 and means[1] < 0 and means[2] > 0, "above the line at low and high flow, below it in the middle: the data bend")
print(f"standard deviation of the residuals: {r.std():.2f} MWh")

# %% [markdown]
# **Look at.** The residuals add up to zero and are orthogonal to the flow, as they must be. Yet they are
# positive at both ends and negative in the middle: energy does not grow along a straight line. The line is
# the best *line*; the model is too simple. Day 3 fits the curve.

# %% [markdown]
# ## ✱ Stretch · Add a squared-flow column
#
# Build a design matrix with three columns: ones, flow and flow squared. Solve the normal equations again.
# What happens to the standard deviation of the residuals, and to the pattern of the thirds?

# %%
def stretch():
    # BEGIN SOLUTION
    X3 = np.column_stack([np.ones(len(y)), d["flow"], d["flow"] ** 2])
    w3 = np.linalg.solve(X3.T @ X3, X3.T @ y)
    r3 = y - X3 @ w3
    print("coefficients:", w3, "| residual standard deviation:", round(float(r3.std()), 2))
    print("thirds:", [round(float(r3[t].mean()), 2) for t in thirds])
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. What are the entries of `X.T @ X` when `X` has a column of ones and a column q?
#    <details><summary>Answer</summary>[[n, Σq], [Σq, Σq²]]: the sums on the left of the two normal equations.</details>
# 2. `X.T @ r` is zero. Does that prove the line is a good model?
#    <details><summary>Answer</summary>No. It proves the line is the best line. The residuals can still bend, as they do here.</details>
# 3. The slope is about 7 MWh per thousand cubic metres. Where may the plant manager use it?
#    <details><summary>Answer</summary>Inside the range of flows in these 90 days, as an average. Outside it the bend makes the line wrong.</details>
#
# ## Carry forward
#
# Lab 2.2 adds a second input to this fit. Lab 3.3 fits the curve `a + b q²` by gradient descent.
