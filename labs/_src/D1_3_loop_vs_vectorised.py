# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 1.3 · A loop against a vectorised product
#
# Day 1 · Session 3 (Loops versus vectorised code) · 25 min.
#
# The same matrix product, written as three loops and as one array expression, does the same arithmetic. You count that arithmetic by hand, count it in code, and time both to see where the difference comes from.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** Matrices drawn in the lab with a fixed seed, and `data/pumps.csv`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: the operations of one small product, and a broadcast shape (H5) (5')
# - [ ] 2 · The product as three loops, with an operation counter (7')
# - [ ] 3 · Time the loop against the array operator at three sizes (7')
# - [ ] 4 · Broadcasting: centre eight channels without a loop (6')
# - [ ] ✱ Stretch · Time a loop over rows only, between the two extremes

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
import time
np.set_printoptions(precision=4, suppress=True)
print("mode:", U.MODE)

# %% [markdown]
# ## 1 · By hand: count the operations (5')
#
# The product of an (m, n) matrix and an (n, p) matrix has m × p entries. Each entry is a dot product of n
# pairs: n multiplications and n - 1 additions.
#
# For A of shape (2, 3) and B of shape (3, 2):
#
# - how many multiplications does A @ B need, and how many additions?
# - the same for two (100, 100) matrices: how many multiplications?
#
# **H5.** Broadcasting stretches a smaller array along a missing axis. What is the shape of an array of shape
# (4, 3) minus an array of shape (3,)? And of (4, 3) minus (4,)? Answer with a tuple, or the word `"error"`.
#
# ✏️ **Exercise** · Keys `mults_2x3x2`, `adds_2x3x2`, `mults_100`, `shape_43_minus_3`, `shape_43_minus_4`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"mults_2x3x2": 12, "adds_2x3x2": 8, "mults_100": 1_000_000,
            "shape_43_minus_3": (4, 3), "shape_43_minus_4": "error"}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None

# %% [markdown]
# ## 2 · The product as three loops, with a counter (7')
#
# ✏️ **Exercise** · Write `loop_product(A, B)`. It returns the product as a list of lists **and** the number of
# multiplications and additions it did. Start each entry from the first product, so that an entry of n terms
# costs n multiplications and n - 1 additions. Plain Python: `for` loops, no `@`.

# %%
def loop_product(A, B):
    m, n, p = len(A), len(B), len(B[0])
    C = [[0.0] * p for _ in range(m)]
    mults = adds = 0
    # BEGIN SOLUTION
    for i in range(m):
        for j in range(p):
            total = A[i][0] * B[0][j]
            mults += 1
            for k in range(1, n):
                total += A[i][k] * B[k][j]
                mults += 1
                adds += 1
            C[i][j] = total
    # END SOLUTION
    return C, mults, adds


# %%
rng = np.random.default_rng(U.SEED)
A23, B32 = rng.integers(0, 5, (2, 3)), rng.integers(0, 5, (3, 2))
try:
    C, mults, adds = loop_product(A23.tolist(), B32.tolist())
    _, mults100, _ = loop_product(np.ones((100, 100)).tolist(), np.ones((100, 100)).tolist())
    done = mults > 0
except NotImplementedError:
    done = False
if not done:
    C, mults, adds, mults100 = (U.reference("d1_3", k) for k in ["C", "mults", "adds", "mults100"])
U.keep("d1_3", "C", C), U.keep("d1_3", "mults", mults), U.keep("d1_3", "adds", adds), U.keep("d1_3", "mults100", mults100)
U.check(np.allclose(C, A23 @ B32), "the loop gives the same product as A @ B")


def shape_of(f):
    try:
        return f().shape
    except ValueError:
        return "error"


U.hand_check(hand, {"mults_2x3x2": mults, "adds_2x3x2": adds, "mults_100": mults100,
                    "shape_43_minus_3": shape_of(lambda: np.ones((4, 3)) - np.ones(3)),
                    "shape_43_minus_4": shape_of(lambda: np.ones((4, 3)) - np.ones(4))})

# %% [markdown]
# ## 3 · Time the loop against `@` (7')
#
# Both do n³ multiplications for two (n, n) matrices. Time them at three sizes.
#
# ✏️ **Exercise** · Write `time_both(n)`: draw two (n, n) matrices with `rng.random((n, n))`, time
# `loop_product` on their `.tolist()` versions and `A @ B` on the arrays, with `time.perf_counter()` before
# and after each. Return `(seconds_loop, seconds_array)`.

# %%
def time_both(n):
    A, B = rng.random((n, n)), rng.random((n, n))
    # BEGIN SOLUTION
    t0 = time.perf_counter()
    loop_product(A.tolist(), B.tolist())
    t1 = time.perf_counter()
    A @ B
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1
    # END SOLUTION


# %%
sizes = U.pick([40, 80, 160], [20, 40, 80])
np.ones((200, 200)) @ np.ones((200, 200))   # a first product wakes the library up, so it is not timed
rows = []
for n in sizes:
    try:
        t_loop, t_array = time_both(n)
    except NotImplementedError:
        t_loop, t_array = U.reference("d1_3", f"time_{n}")
    U.keep("d1_3", f"time_{n}", [t_loop, t_array])
    rows.append([n, n ** 3, t_loop, max(t_array, 1e-7), t_loop / max(t_array, 1e-7)])
U.table(["n", "multiplications", "loop (s)", "array (s)", "loop / array"], rows, fmt="{:.3g}")
U.check(all(r[2] > r[3] for r in rows), "the loop is slower at every size")
U.check(rows[-1][2] / rows[0][2] > 20, "the loop's time grows roughly with n cubed: 4 times n, about 64 times the time")

# %% [markdown]
# **Look at.** The operation count is the same in both columns: n³. The array version is hundreds or
# thousands of times faster because its loop runs in compiled code over numbers stored side by side in
# memory, while each step of the Python loop looks up objects, checks types and creates new number objects.
# Vectorising does not change the mathematics or the count. It changes who runs the loop. Timings differ
# from one machine to the next; the ratio is what to read.

# %% [markdown]
# ## 4 · Broadcasting: centre eight channels without a loop (6')
#
# `X` is (40, 8). `X.mean(axis=0)` is the mean of each channel, of shape (8,). Subtracting it from every row
# is a loop over 40 pumps, or one broadcast: NumPy lines up the last axes, (40, 8) and (8,), and repeats the
# smaller array along the missing one.
#
# ✏️ **Exercise** · Write `centre(X)` in one line, with no loop: every channel minus its mean.

# %%
def centre(X):
    # BEGIN SOLUTION
    return X - X.mean(axis=0)
    # END SOLUTION


# %%
names, kinds, X = U.pumps()
try:
    Xc = centre(X)
except NotImplementedError:
    Xc = U.reference("d1_3", "Xc")
U.keep("d1_3", "Xc", np.round(Xc, 6))
by_loop = np.array([[X[i, j] - X[:, j].mean() for j in range(8)] for i in range(40)])
U.check(Xc.shape == (40, 8) and np.allclose(Xc, by_loop), "the broadcast equals the double loop")
U.check(np.allclose(Xc.mean(axis=0), 0), "every centred channel has mean 0")
# The per-pump mean has shape (40,): it does not line up with the last axis of (40, 8)
try:
    X - X.mean(axis=1)
except ValueError as e:
    print("X - X.mean(axis=1) fails:", e)
print("with keepdims the shape is", X.mean(axis=1, keepdims=True).shape, "and the subtraction works:",
      (X - X.mean(axis=1, keepdims=True)).shape)

# %% [markdown]
# ## ✱ Stretch · Between the two extremes
#
# Write a product with **one** Python loop, over the rows of A, where each row of the result is `A[i] @ B`.
# Time it at the largest size. Where does it fall between the triple loop and `A @ B`?

# %%
def stretch():
    # BEGIN SOLUTION
    n = sizes[-1]
    A, B = rng.random((n, n)), rng.random((n, n))
    t0 = time.perf_counter()
    C1 = np.array([A[i] @ B for i in range(n)])
    t1 = time.perf_counter()
    print(f"one loop over rows, n = {n}: {t1 - t0:.4f} s; equal to A @ B: {np.allclose(C1, A @ B)}")
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. Two (200, 200) matrices. How many multiplications does their product need?
#    <details><summary>Answer</summary>200 × 200 × 200 = 8,000,000, whichever way the code is written.</details>
# 2. What does vectorising a loop change?
#    <details><summary>Answer</summary>Where the loop runs: in compiled code over packed numbers, not in the Python interpreter. The number of arithmetic operations stays the same.</details>
# 3. `X` is (40, 8). Which of `X - X.mean(axis=0)` and `X - X.mean(axis=1)` works, and why?
#    <details><summary>Answer</summary>The first: (8,) lines up with the last axis of (40, 8). The second has shape (40,), which does not; it needs keepdims=True to become (40, 1).</details>
#
# ## Carry forward
#
# From here on every lab is written with array expressions. When a shape error appears, write the shapes
# down, as in step 1.
