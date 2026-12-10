# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 3.4 · A penalty on coefficient size
#
# Day 3 · Session 4 (Penalties and their effect) · 25 min.
#
# In lab 2.2 two flow meters that say the same thing made the coefficients swing between +21 and -14. One cure is to make large coefficients cost something: add a penalty on their size to the loss. You work out by hand what a penalty does to one coefficient, add it to gradient descent, and measure what it buys and what it costs.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/daily.csv`: the two flow meters and energy. Nothing from lab 2.2 is needed: the two-meter fit is rebuilt here. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: the minimiser with a penalty, at two strengths (5')
# - [ ] 2 · The penalised loss and its gradient (5')
# - [ ] 3 · Fit at four penalty strengths (6')
# - [ ] 4 · Fit error and coefficients against the penalty: one table (5')
# - [ ] 5 · Fit on two halves of the data: does the swing shrink (4')
# - [ ] ✱ Stretch · Run descent on a loss with two valleys from two starting points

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
# ## 1 · By hand: the minimiser with a penalty (5')
#
# Without a penalty the loss (w - 3)² is lowest at w = 3. Add a penalty on the size of w:
#
# ```
# J(w) = (w - 3)² + λ w²
# ```
#
# 1. Differentiate J, set the derivative to zero and solve for w. You get a formula with λ in it.
# 2. Evaluate it for λ = 0.5 and for λ = 2.
# 3. For λ = 2, what is the fit part (w - 3)² at the minimiser?
#
# ✏️ **Exercise** · Keys `w_half` (λ = 0.5), `w_two` (λ = 2), `fit_two`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"w_half": 2, "w_two": 1, "fit_two": 4}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
shrunk = lambda lam: 3 / (1 + lam)
U.hand_check(hand, {"w_half": shrunk(0.5), "w_two": shrunk(2), "fit_two": (shrunk(2) - 3) ** 2})

# %% [markdown]
# **Look at.** w = 3 / (1 + λ). The penalty pulls the coefficient towards zero, more as λ grows, and the fit
# gets worse: at λ = 2 the fit part is 4 where it could have been 0. A penalty **buys** small coefficients
# and **pays** in fit. Whether that is a good trade depends on what the large coefficients were made of.

# %% [markdown]
# ## 2 · The penalised loss and its gradient (5')
#
# The fit: energy ≈ w0 + w1 × A + w2 × B, with A and B the two flow meters, each scaled. The penalised loss:
#
# ```
# J(w) = mean(r²) + λ × (w1² + w2²)          r = X @ w - y
# ```
#
# The intercept w0 is not penalised: it is a level, not an effect. The gradient is the one of lab 3.3 for
# three columns, `2 × X.T @ r / n`, plus the slope of the penalty: `2 × λ × [0, w1, w2]`.
#
# ✏️ **Exercise** · Write `penalised_gradient(w, X, y, lam)`.

# %%
d = U.daily()
scale = lambda v: (v - v.mean()) / v.std()
X = np.column_stack([np.ones(90), scale(d["ft_a"]), scale(d["ft_b"])])
y = d["energy"]


def penalised_loss(w, X, y, lam):
    r = X @ w - y
    return (r ** 2).mean() + lam * (w[1] ** 2 + w[2] ** 2)


def penalised_gradient(w, X, y, lam):
    # BEGIN SOLUTION
    r = X @ w - y
    return 2 * X.T @ r / len(y) + 2 * lam * np.array([0.0, w[1], w[2]])
    # END SOLUTION


# %%
w_test = np.array([40.0, 5.0, 3.0])
try:
    g = np.asarray(penalised_gradient(w_test, X, y, 0.1), dtype=float)
except NotImplementedError:
    g = U.reference("d3_4", "g")
U.keep("d3_4", "g", g)
h = 1e-6
fd = np.array([(penalised_loss(w_test + h * e, X, y, 0.1) - penalised_loss(w_test - h * e, X, y, 0.1)) / (2 * h) for e in np.eye(3)])
print("gradient:", g, "| by central differences:", fd)
U.check(np.allclose(g, fd, rtol=1e-5, atol=1e-6), "the penalised gradient matches a finite-difference check")

# %% [markdown]
# ## 3 · Fit at four penalty strengths (6')
#
# ✏️ **Exercise** · Write `fit_penalised(X, y, lam, rate=0.2, steps=STEPS)`: gradient descent from
# `w = np.zeros(3)` with your penalised gradient. Return `w`.

# %%
STEPS = 4000


def fit_penalised(X, y, lam, rate=0.2, steps=STEPS):
    w = np.zeros(X.shape[1])
    # BEGIN SOLUTION
    for _ in range(steps):
        w = w - rate * penalised_gradient(w, X, y, lam)
    # END SOLUTION
    return w


# %%
def exact(X, y, lam):
    """The exact minimiser, from the normal equations with the penalty added on the diagonal."""
    P = np.diag([0.0, 1.0, 1.0])
    return np.linalg.solve(X.T @ X / len(y) + lam * P, X.T @ y / len(y))


LAMS = [0.0, 0.01, 0.1, 1.0]
fits = {}
for lam in LAMS:
    if lam == 0:
        fits[lam] = np.linalg.lstsq(X, y, rcond=None)[0]     # see the note below
        continue
    try:
        w = fit_penalised(X, y, lam)
        if not np.any(w):
            raise NotImplementedError
    except NotImplementedError:
        w = U.reference("d3_4", f"w_{lam}")
    U.keep("d3_4", f"w_{lam}", w)
    fits[lam] = np.asarray(w)
    U.check(np.allclose(fits[lam], exact(X, y, lam), atol=1e-4), f"λ = {lam}: descent reaches the exact penalised minimiser")

# %% [markdown]
# **A note on λ = 0.** Without a penalty the loss has a valley whose floor is almost flat along the direction
# "raise one meter's coefficient, lower the other's". Descent crawls along it and would need hundreds of
# thousands of steps, so the row for λ = 0 uses the exact least-squares answer. Any penalty tilts that floor
# and descent arrives quickly. That flat floor *is* the problem of lab 2.2, seen as a landscape.

# %% [markdown]
# ## 4 · Fit error and coefficients against the penalty (5')

# %%
rows = []
for lam, w in fits.items():
    rmse = float(np.sqrt(((X @ w - y) ** 2).mean()))
    rows.append([lam, w[1], w[2], w[1] + w[2], rmse])
U.keep("d3_4", "table", rows)
U.table(["λ", "meter A", "meter B", "A + B", "fit error (MWh)"], rows, fmt="{:.3f}")
U.check(abs(rows[1][1] - rows[1][2]) < 0.2 * abs(rows[0][1] - rows[0][2]),
        "a small penalty already brings the two coefficients close to each other")
U.check(rows[1][4] < rows[0][4] + 0.05, "at λ = 0.01 the fit error has barely moved")
U.check(rows[3][4] > rows[0][4] + 1.0 and rows[3][3] < 0.8 * rows[0][3], "at λ = 1 the fit is clearly worse: the penalty now shrinks the real effect too")

# %% [markdown]
# **Look at.** Read the table from top to bottom. At λ = 0 the split between the meters is arbitrary. A
# small penalty makes the split nearly even, which is the sensible answer for two copies of one signal, and
# costs almost nothing in fit: the wild part of the coefficients was noise. A large penalty then starts to
# shrink the *sum*, the real effect of flow on energy, and the fit error rises. The penalty strength is a
# dial you choose and must be able to defend.

# %% [markdown]
# ## 5 · Two halves of the data: does the swing shrink (4')

# %%
first, second = slice(0, 45), slice(45, 90)
swing = {}
for lam in [0.0, 0.1]:
    pair = []
    for rows_ in (first, second):
        if lam == 0:
            pair.append(np.linalg.lstsq(X[rows_], y[rows_], rcond=None)[0])
        else:
            try:
                w = fit_penalised(X[rows_], y[rows_], lam)
                if not np.any(w):
                    raise NotImplementedError
            except NotImplementedError:
                w = U.reference("d3_4", f"half_{rows_.start}")
            U.keep("d3_4", f"half_{rows_.start}", w)
            pair.append(np.asarray(w))
    swing[lam] = abs(pair[1][1] - pair[0][1])
    print(f"λ = {lam}: meter A's coefficient is {pair[0][1]:.2f} on days 1 to 45 and {pair[1][1]:.2f} on days 46 to 90")
U.keep("d3_4", "swing", [swing[0.0], swing[0.1]])
U.check(swing[0.1] < 0.1 * swing[0.0], "with the penalty the coefficient moves less than a tenth as far between the two halves")

# %% [markdown]
# ## ✱ Stretch · A loss with two valleys
#
# Every loss so far had one lowest point: such losses are called **convex**, and descent finds the bottom
# from anywhere. This one is not: f(w) = w⁴ - 3w² + w, with slope 4w³ - 6w + 1. Run gradient descent with
# rate 0.01 for 2,000 steps from w = -2 and from w = 2. Where does each run end, and which end is lower?

# %%
def stretch():
    # BEGIN SOLUTION
    f = lambda w: w ** 4 - 3 * w ** 2 + w
    for start in (-2.0, 2.0):
        w = start
        for _ in range(2000):
            w = w - 0.01 * (4 * w ** 3 - 6 * w + 1)
        print(f"from {start:+.0f}: ends at w = {w:.3f}, f = {f(w):.3f}")
    # Two valleys. The run from +2 stops in the shallower one, a local minimum: descent only sees the slope
    # where it stands. The losses of neural networks are of this kind.
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. What does a penalty λ × w² add to the gradient?
#    <details><summary>Answer</summary>2 λ w: a pull towards zero that grows with the coefficient.</details>
# 2. At λ = 0.01 the coefficients changed from about -13 and +27 to two values near 7, and the fit error did not move. What was removed?
#    <details><summary>Answer</summary>The arbitrary split between two copies of one signal. It contributed nothing to the fit, so removing it cost nothing.</details>
# 3. When does a penalty hurt?
#    <details><summary>Answer</summary>When it is strong enough to shrink coefficients that carry real effects: the fit error rises and predictions are biased towards the mean.</details>
#
# ## Carry forward
#
# A penalty on coefficient size is called ridge regression, or weight decay when training neural networks.
# You will meet it under both names in the two badge tracks.
