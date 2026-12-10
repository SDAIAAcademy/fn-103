# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 1.4 · The two redundant sensors
#
# Day 1 · Session 4 (Rank and redundant sensors) · 25 min.
#
# The hourly log of high-pressure train A has ten tags. The instrumentation engineer suspects that two of them are not instruments at all but values the control system computes from other tags. You find the rank of a small matrix by hand, then find the two derived tags and write down the relation behind each.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/hourly.csv`: 720 hours, ten tags. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: the rank of a 3 by 3 matrix (H6) (5')
# - [ ] 2 · The rank of the hourly log: ten columns, how many independent (4')
# - [ ] 3 · Regress each tag on the other nine: which have no residual (8')
# - [ ] 4 · Read the two relations from the coefficients (5')
# - [ ] 5 · Drop the two derived tags and check the rank again (3')
# - [ ] ✱ Stretch · Round the log to two decimals and see what the rank reports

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
# ## 1 · By hand: the rank of a 3 by 3 matrix (5')
#
# ```
# T = [ 1  2  3 ]
#     [ 2  4  6 ]
#     [ 1  0  1 ]
# ```
#
# The **rank** is the number of rows (or columns: it is the same number) that are not combinations of the
# others. Look for a row that is a multiple of another, or a sum of others.
#
# **H6.** What is the rank of T? Which number times row 1 gives row 2? And for the columns: column 3 equals
# column 1 plus which multiple of column 2?
#
# ✏️ **Exercise** · Keys `rank_T`, `row2_over_row1`, `col2_multiple`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"rank_T": 2, "row2_over_row1": 2, "col2_multiple": 1}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
T = np.array([[1.0, 2, 3], [2, 4, 6], [1, 0, 1]])
U.hand_check(hand, {"rank_T": np.linalg.matrix_rank(T), "row2_over_row1": T[1, 0] / T[0, 0],
                    "col2_multiple": (T[0, 2] - T[0, 0]) / T[0, 1]})

# %% [markdown]
# ## 2 · The rank of the hourly log (4')
#
# `H` has one row per hour and one column per tag: (720, 10). If all ten tags were independent instruments,
# its rank would be 10.
#
# ✏️ **Exercise** · Write `rank_of(H)` with `np.linalg.matrix_rank`.

# %%
tags, H = U.hourly()
print("H:", H.shape)
print("tags:", tags)


def rank_of(H):
    # BEGIN SOLUTION
    return int(np.linalg.matrix_rank(H))
    # END SOLUTION


# %%
try:
    r = rank_of(H)
except NotImplementedError:
    r = U.reference("d1_4", "rank")
U.keep("d1_4", "rank", r)
print("rank:", r, "of", H.shape[1], "columns")
U.check(r == 8, "the rank is 8: two columns add nothing that the others do not already say")

# %% [markdown]
# ## 3 · Which tags have no residual (8')
#
# The rank says *how many* columns are redundant, not *which*. To find them, try to write each tag as a
# combination of the other nine. `np.linalg.lstsq(A, y, rcond=None)[0]` returns the coefficients of the best
# combination of the columns of `A` for `y` (Day 2 explains how). If the leftover `y - A @ coef` is zero, the
# tag is a combination of the others.
#
# ✏️ **Exercise** · Write `leftover(H, j)`: take column j as `y` and the other nine columns as `A`
# (`np.delete(H, j, axis=1)`), fit, and return the largest absolute value of `y - A @ coef`.

# %%
def leftover(H, j):
    # BEGIN SOLUTION
    y = H[:, j]
    A = np.delete(H, j, axis=1)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.abs(y - A @ coef).max())
    # END SOLUTION


# %%
try:
    left = [leftover(H, j) for j in range(10)]
except NotImplementedError:
    left = U.reference("d1_4", "left")
U.keep("d1_4", "left", left)
U.table(["tag", "largest leftover"], [[t, v] for t, v in zip(tags, left)], fmt="{:.2e}")
in_a_relation = [t for t, v in zip(tags, left) if v < 1e-8]
print("tags that are exact combinations of others:", in_a_relation)
U.check(len(in_a_relation) == 5, "five tags have no leftover: they sit in exact relations")

# %% [markdown]
# **Look at.** Five tags, not two. A relation such as c = a - b has three members, and each can be written
# from the other two: a = b + c. The rank drops by one per relation, however many tags the relation ties
# together. The leftovers of the other five tags are far from zero: those are real, separate measurements.
# "Zero" here means about 0.0000000001: computers store numbers with about 16 digits, so an exact relation
# leaves a leftover near 1e-12, never exactly 0.

# %% [markdown]
# ## 4 · Read the two relations from the coefficients (5')
#
# ✏️ **Exercise** · Write `relation(H, j)`: the same fit as in step 3, but return the nine coefficients,
# rounded to three decimals (`np.round(coef, 3)`).

# %%
def relation(H, j):
    # BEGIN SOLUTION
    A = np.delete(H, j, axis=1)
    coef = np.linalg.lstsq(A, H[:, j], rcond=None)[0]
    return np.round(coef, 3)
    # END SOLUTION


# %%
found = {}
for name in ["dp_bar", "power_kw"]:
    j = tags.index(name)
    try:
        coef = relation(H, j)
    except NotImplementedError:
        coef = U.reference("d1_4", f"coef_{name}")
    U.keep("d1_4", f"coef_{name}", coef)
    others = [t for t in tags if t != name]
    found[name] = {t: float(c) for t, c in zip(others, coef) if abs(c) > 1e-3}
    print(name, "=", " ".join(f"{c:+.3f} x {t}" for t, c in found[name].items()))
U.check(found["dp_bar"] == {"suction_bar": -1.0, "discharge_bar": 1.0}, "dp_bar = discharge_bar - suction_bar")
U.check(list(found["power_kw"]) == ["current_a"] and abs(found["power_kw"]["current_a"] - 9.374) < 1e-3,
        "power_kw = 9.374 x current_a")

# %% [markdown]
# **Look at.** The algebra finds the two relations. It cannot say which member of a relation is the computed
# one: `suction_bar = discharge_bar - dp_bar` fits just as exactly. That takes knowledge of the plant: a
# differential pressure is the difference of two pressure transmitters, and the power of a motor at a fixed
# voltage is its current times a constant. The instrumentation engineer confirms: `dp_bar` and `power_kw` are computed tags.

# %% [markdown]
# ## 5 · Drop the two derived tags (3')

# %%
keep = [t for t in tags if t not in ("dp_bar", "power_kw")]
H8 = H[:, [tags.index(t) for t in keep]]
r8 = int(np.linalg.matrix_rank(H8))
U.keep("d1_4", "rank8", r8)
print("kept:", keep)
U.check(H8.shape == (720, 8) and r8 == 8, "eight columns, rank 8: every remaining tag is an independent measurement")

# %% [markdown]
# ## ✱ Stretch · Round the log to two decimals
#
# A historian that stores two decimals breaks the exact relations. Round `H` with `np.round(H, 2)`, ask for
# the rank again, then print the ten singular values (`np.linalg.svd(Hr, compute_uv=False)`). What does the
# rank report now, and what do the two smallest singular values still tell you?

# %%
def stretch():
    # BEGIN SOLUTION
    Hr = np.round(H, 2)
    print("rank after rounding:", np.linalg.matrix_rank(Hr))
    print("singular values:", np.linalg.svd(Hr, compute_uv=False))
    # The rank says 10: rounding errors of 0.005 are far above the default tolerance. The two smallest
    # singular values are still hundreds of times smaller than the eighth: the relations hold "nearly".
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. A log has 12 columns and rank 9. How many relations tie its columns together?
#    <details><summary>Answer</summary>Three. Each independent relation lowers the rank by one.</details>
# 2. Five tags had no leftover. Why does removing two of them, and not five, restore full rank?
#    <details><summary>Answer</summary>There are two relations. Removing one member of each breaks it; the other members are then independent.</details>
# 3. A leftover of 3e-13 was called zero. Why not insist on exactly 0?
#    <details><summary>Answer</summary>Floating-point numbers carry about 16 digits. Arithmetic on them leaves errors near 1e-13 at this size of number, so every test for "zero" needs a tolerance.</details>
#
# ## Carry forward
#
# Day 2 fits energy from flow. Lab 2.2 shows what happens when two inputs are *nearly* a combination of each
# other: the rank is full on paper and the fit still misbehaves.
