# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 1.2 · Scaling and rotation, shape first
#
# Day 1 · Session 2 (Matrices as transformations) · 25 min.
#
# A matrix is a rule that turns one vector into another. You apply a scaling and a rotation by hand, predict the shape of five products before running them, rebuild the scaling of lab 1.1 as one diagonal matrix, and turn a vibration sensor that the instrumentation engineer found mounted at an angle back into place.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/pumps.csv` (40 pumps, eight channels) and `data/vibration_xy.csv` (240 readings of the two-axis vibration sensor on pump P17). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: a scaling and a rotation applied to one vector (H3, H4) (6')
# - [ ] 2 · Predict five shapes, then run them (5')
# - [ ] 3 · A diagonal scaling matrix that standardises eight channels (6')
# - [ ] 4 · A rotation matrix that undoes a sensor mounted at an angle (6')
# - [ ] 5 · Scale then rotate, as one matrix (2')
# - [ ] ✱ Stretch · Find the mount angle yourself from the readings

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
# ## 1 · By hand: scale, then rotate (6')
#
# One reading v = (3, 4), and two matrices:
#
# ```
# S = [ 2    0  ]      R = [ 0  -1 ]
#     [ 0   0.5 ]          [ 1   0 ]
# ```
#
# A matrix times a vector: each entry of the result is the dot product of one **row** of the matrix with the
# vector.
#
# **H3.** Compute S v and R v. Compute the norm of R v and compare it with the norm of v.
# **H4.** Compute the product M = R S (each entry: a row of R times a column of S), then M v.
#
# ✏️ **Exercise** · Return your answers with the keys `Sv_1`, `Sv_2`, `Rv_1`, `Rv_2`, `norm_Rv`,
# `M_11`, `M_12`, `M_21`, `M_22`, `Mv_1`, `Mv_2` (the index is the row, then the column).

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"Sv_1": 6, "Sv_2": 2, "Rv_1": -4, "Rv_2": 3, "norm_Rv": 5,
            "M_11": 0, "M_12": -0.5, "M_21": 2, "M_22": 0, "Mv_1": -2, "Mv_2": 6}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None

v = np.array([3.0, 4.0])
S = np.array([[2.0, 0.0], [0.0, 0.5]])
R = np.array([[0.0, -1.0], [1.0, 0.0]])
M = R @ S
U.hand_check(hand, {"Sv_1": (S @ v)[0], "Sv_2": (S @ v)[1], "Rv_1": (R @ v)[0], "Rv_2": (R @ v)[1],
                    "norm_Rv": np.sqrt((R @ v) @ (R @ v)),
                    "M_11": M[0, 0], "M_12": M[0, 1], "M_21": M[1, 0], "M_22": M[1, 1],
                    "Mv_1": (M @ v)[0], "Mv_2": (M @ v)[1]})

# %% [markdown]
# **Look at.** S stretches the first channel and squeezes the second: a change of units. R turns the vector a
# quarter turn and keeps its length, 5. M = R S does both in one step: first S, then R (read a product from
# the right).

# %% [markdown]
# ## 2 · Predict five shapes, then run them (5')
#
# The shape rule: `(m, n) @ (n, p)` gives `(m, p)`. The two inner numbers must be equal; a vector of shape
# `(n,)` on the right uses up the last axis.
#
# | | Product | Shapes |
# |---|---|---|
# | a | `X @ D` | (40, 8) @ (8, 8) |
# | b | `X @ w` | (40, 8) @ (8,) |
# | c | `X.T @ X` | (8, 40) @ (40, 8) |
# | d | `V @ R` | (240, 2) @ (2, 2) |
# | e | `R @ V` | (2, 2) @ (240, 2) |
#
# ✏️ **Exercise** · Return your predictions as tuples, such as `(40, 8)` or `(40,)`, or the word `"error"` when
# the product cannot be formed. Keys `a` to `e`. Predict first, then run the check.

# %%
def my_shape_predictions():
    # BEGIN SOLUTION
    return {"a": (40, 8), "b": (40,), "c": (8, 8), "d": (240, 2), "e": "error"}
    # END SOLUTION


# %%
names, kinds, X = U.pumps()
V = U.vibration_xy()
D = np.eye(8)
w = np.ones(8)


def shape_of(f):
    try:
        return f().shape
    except ValueError:
        return "error"


actual = {"a": shape_of(lambda: X @ D), "b": shape_of(lambda: X @ w), "c": shape_of(lambda: X.T @ X),
          "d": shape_of(lambda: V @ R), "e": shape_of(lambda: R @ V)}
try:
    predicted = my_shape_predictions()
except NotImplementedError:
    predicted = None
U.hand_check(predicted, actual)

# %% [markdown]
# ## 3 · A scaling matrix that standardises eight channels (6')
#
# Lab 1.1 used `U.scaled(X)`: each column minus its mean, divided by its standard deviation. Dividing column
# j by a number is a multiplication by a **diagonal** matrix with one over that number at position (j, j).
#
# ✏️ **Exercise** · Write `scaling_matrix(X)`: the (8, 8) diagonal matrix with `1 / X.std(axis=0)` on its
# diagonal (`np.diag` builds a diagonal matrix from a vector).

# %%
def scaling_matrix(X):
    # BEGIN SOLUTION
    return np.diag(1 / X.std(axis=0))
    # END SOLUTION


# %%
try:
    D = scaling_matrix(X)
except NotImplementedError:
    D = U.reference("d1_2", "D")
U.keep("d1_2", "D", D)
Z = (X - X.mean(axis=0)) @ D          # (40, 8) @ (8, 8): every pump scaled in one product
U.check(D.shape == (8, 8) and np.count_nonzero(D) == 8, "D is 8 by 8 with eight non-zero entries, all on the diagonal")
U.check(np.allclose(Z, U.scaled(X)), "(X - mean) @ D equals the scaled table of lab 1.1")
U.check(np.allclose(Z.std(axis=0), 1), "every scaled channel has standard deviation 1")
print("diagonal of D:", np.diag(D))

# %% [markdown]
# ## 4 · A rotation that undoes a sensor mounted at an angle (6')
#
# The vibration sensor of pump P17 has two axes. It should report horizontal and vertical vibration.
# The instrumentation engineer found it mounted turned **30 degrees anticlockwise**, so each reading is the true one rotated by 30
# degrees. Rotating every reading by **-30 degrees** puts it back.
#
# The matrix that rotates a vector by an angle t (anticlockwise, in radians):
#
# ```
# [ cos t   -sin t ]
# [ sin t    cos t ]
# ```
#
# ✏️ **Exercise** · Write `rotation(degrees)` that returns this (2, 2) matrix. `np.deg2rad` converts the angle.

# %%
def rotation(degrees):
    # BEGIN SOLUTION
    t = np.deg2rad(degrees)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    # END SOLUTION


# %%
try:
    R90, Rback = rotation(90), rotation(-30)
except NotImplementedError:
    R90, Rback = U.reference("d1_2", "R90"), U.reference("d1_2", "Rback")
U.keep("d1_2", "R90", R90)
U.keep("d1_2", "Rback", Rback)
U.check(np.allclose(R90, [[0, -1], [1, 0]]), "rotation(90) is the matrix R of step 1")

# V holds one reading per ROW, so the matrix goes on the right, transposed: (240, 2) @ (2, 2)
fixed = V @ Rback.T
cov_before = np.cov(V.T)[0, 1]
cov_after = np.cov(fixed.T)[0, 1]
print(f"measured axes: spread {V.std(axis=0)}, covariance between the axes {cov_before:.2f}")
print(f"rotated back:  spread {fixed.std(axis=0)}, covariance between the axes {cov_after:.2f}")
U.keep("d1_2", "spread_after", fixed.std(axis=0))
U.check(abs(cov_after) < 0.05 * abs(cov_before), "after the rotation the two axes no longer move together")
U.check(np.allclose(np.sqrt((V ** 2).sum(axis=1)), np.sqrt((fixed ** 2).sum(axis=1))),
        "a rotation changed no reading's length")

# %% [markdown]
# **Look at.** Before the rotation both axes shook and moved together. After it, nearly all the vibration is
# on the first (horizontal) axis: about 2.9 mm/s against 0.8. The pump did not change; the description of it
# did.

# %% [markdown]
# ## 5 · Scale then rotate, as one matrix (2')
#
# Two steps are one matrix: the product. The order matters.

# %%
D2 = np.diag(1 / fixed.std(axis=0))        # put both corrected axes on unit spread
one = D2 @ Rback                           # first rotate back, then scale (read from the right)
two_steps = (V @ Rback.T) @ D2.T
U.check(np.allclose(V @ one.T, two_steps), "one product with D2 @ Rback equals the two steps")
U.check(not np.allclose(D2 @ Rback, Rback @ D2), "D2 @ Rback differs from Rback @ D2: the order matters")

# %% [markdown]
# ## ✱ Stretch · Find the mount angle yourself
#
# Suppose nobody told you the angle. Try every angle from 0 to 90 degrees in steps of one degree, rotate back
# by it, and keep the angle at which the covariance between the two axes is closest to zero.

# %%
def stretch():
    # BEGIN SOLUTION
    angles = np.arange(0, 91)
    covs = [abs(np.cov((V @ rotation(-a).T).T)[0, 1]) for a in angles]
    print("the covariance is closest to zero at", angles[int(np.argmin(covs))], "degrees")
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. `X` is (40, 8) and `w` is (8,). What is `X @ w`, in words?
#    <details><summary>Answer</summary>A vector of 40 numbers: for each pump, a weighted sum of its eight channels.</details>
# 2. Which of S and R changes the length of a vector?
#    <details><summary>Answer</summary>S. A rotation keeps every length; a scaling does not, unless every factor is 1.</details>
# 3. Readings are stored one per row in `V`. Why `V @ R.T` and not `R @ V`?
#    <details><summary>Answer</summary>R @ V needs (2, 2) @ (240, 2): the inner numbers differ. With one reading per row the matrix goes on the right, transposed.</details>
#
# ## Carry forward
#
# The stretch found the angle by trying 91 of them. Lab 2.3 finds such a direction directly: it is the first
# principal component.
