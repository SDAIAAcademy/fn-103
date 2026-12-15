# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 2.3 · Eight channels to two components
#
# Day 2 · Session 3 (Covariance and principal components) · 25 min.
#
# Eight channels per pump are too many to look at. You find, by hand for four points and then in code for the 40 pumps, the two directions along which the pumps differ most, plot every pump on them, and name what the plot shows.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/pumps.csv`: 40 pumps, eight channels. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: covariance, two directions and the share each explains (8')
# - [ ] 2 · Covariance of the eight scaled channels (4')
# - [ ] 3 · Eigenvectors, sorted, and the share explained (5')
# - [ ] 4 · Project and plot the 40 pumps on two components (5')
# - [ ] 5 · Which pump fits no group, and which channels say so (3')
# - [ ] ✱ Stretch · Get the same components from the singular value decomposition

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
# ## 1 · By hand: covariance, two directions, the share of each (8')
#
# Four points with two channels, already centred (each channel has mean 0):
#
# | point | x | y |
# |---|---|---|
# | 1 | 2 | 2 |
# | 2 | -2 | -2 |
# | 3 | 1 | -1 |
# | 4 | -1 | 1 |
#
# 1. The **variance** of x is Σx² / (n - 1). The **covariance** of x and y is Σxy / (n - 1). Compute both
#    (the variance of y equals that of x here). Write the covariance matrix C = [[var, cov], [cov, var]].
# 2. For a matrix of the form [[a, b], [b, a]] the two special directions are (1, 1) and (1, -1). Multiply C
#    by (1, 1): you get a multiple of (1, 1). That multiple is the **eigenvalue** of the direction, and it is
#    the variance of the points along it. Do the same for (1, -1).
# 3. What share of the total variance (the sum of the two eigenvalues) lies along the first direction?
#
# ✏️ **Exercise** · Keys `var_x`, `cov_xy`, `eig_1`, `eig_2` (the larger first), `share_1`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"var_x": 3.333, "cov_xy": 2, "eig_1": 5.333, "eig_2": 1.333, "share_1": 0.8}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
P = np.array([[2.0, 2], [-2, -2], [1, -1], [-1, 1]])
C2 = P.T @ P / (len(P) - 1)
vals2 = np.sort(np.linalg.eigvalsh(C2))[::-1]
print("C =\n", C2, "\nC @ (1, 1) =", C2 @ [1, 1], "  C @ (1, -1) =", C2 @ [1, -1])
U.hand_check(hand, {"var_x": C2[0, 0], "cov_xy": C2[0, 1], "eig_1": vals2[0], "eig_2": vals2[1],
                    "share_1": vals2[0] / vals2.sum()}, tol=0.005)

# %% [markdown]
# ## 2 · The covariance of the eight scaled channels (4')
#
# `Z` is the scaled pump table of Day 1: (40, 8), every channel with mean 0. Its covariance matrix is one
# product, as in step 1: `Z.T @ Z / (n - 1)`, of shape (8, 8).
#
# ✏️ **Exercise** · Write `covariance(Z)`.

# %%
names, kinds, X = U.pumps()
Z = U.scaled(X)


def covariance(Z):
    # BEGIN SOLUTION
    return Z.T @ Z / (len(Z) - 1)
    # END SOLUTION


# %%
try:
    C = covariance(Z)
except NotImplementedError:
    C = U.reference("d2_3", "C")
U.keep("d2_3", "C", np.round(C, 8))
U.check(C.shape == (8, 8) and np.allclose(C, C.T), "an 8 by 8 symmetric matrix: channel against channel")
U.check(np.allclose(C, np.cov(Z.T)), "equal to the library's np.cov")
i, j = U.CHANNELS.index("pressure_bar"), U.CHANNELS.index("power_kw")
k = U.CHANNELS.index("flow_m3h")
print(f"covariance of pressure and power: {C[i, j]:.2f}  |  of pressure and flow: {C[i, k]:.2f}")

# %% [markdown]
# ## 3 · Eigenvectors, sorted, and the share explained (5')
#
# `np.linalg.eigh(C)` returns the eigenvalues of a symmetric matrix in **ascending** order and the matching
# directions as the **columns** of a matrix.
#
# ✏️ **Exercise** · Write `principal(C)`: call `np.linalg.eigh`, reorder so that the largest eigenvalue comes
# first (reorder the columns of the vector matrix in the same way), and return `(values, vectors)`.

# %%
def principal(C):
    # BEGIN SOLUTION
    values, vectors = np.linalg.eigh(C)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]
    # END SOLUTION


# %%
try:
    values, V = principal(C)
except NotImplementedError:
    values, V = U.reference("d2_3", "values"), U.reference("d2_3", "V")
# A direction and its opposite are the same direction: fix the sign so the largest entry is positive
V = V * np.sign(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])])
U.keep("d2_3", "values", values), U.keep("d2_3", "V", np.round(V, 8))
share = values / values.sum()
print("share of the variance per component:", np.round(share, 3))
print(f"the first two together: {share[:2].sum():.1%}")
U.check(np.all(np.diff(values) <= 1e-12), "eigenvalues sorted from largest to smallest")
U.check(np.allclose(C @ V[:, 0], values[0] * V[:, 0]), "C @ v = eigenvalue × v for the first direction, as in step 1")
# The tolerance 1e-6 also covers the reference directions, which are stored rounded to 8 decimals
U.check(abs(V[:, 0] @ V[:, 1]) < 1e-6 and abs(V[:, 0] @ V[:, 0] - 1) < 1e-6, "the directions have length 1 and are orthogonal")
for c in range(2):
    print(f"component {c + 1}:", {ch: round(float(v), 2) for ch, v in zip(U.CHANNELS, V[:, c])})

# %% [markdown]
# ## 4 · Project and plot the 40 pumps (5')
#
# The coordinates of every pump along the first two directions: one product, (40, 8) @ (8, 2).
#
# ✏️ **Exercise** · Write `project(Z, V)`: return `Z @ V[:, :2]`.

# %%
def project(Z, V):
    # BEGIN SOLUTION
    return Z @ V[:, :2]
    # END SOLUTION


# %%
try:
    T = project(Z, V)
except NotImplementedError:
    T = U.reference("d2_3", "T")
U.keep("d2_3", "T", np.round(T, 6))
U.check(T.shape == (40, 2), "two numbers per pump")
U.check(np.allclose(T.var(axis=0, ddof=1), values[:2]), "the variance along each component is its eigenvalue")

plt = U.plt()
fig, ax = plt.subplots(figsize=(7, 5))
for kind, colour in [("intake", "tab:blue"), ("high-pressure", "tab:red"), ("transfer", "tab:green")]:
    rows = [i for i, k in enumerate(kinds) if k == kind]
    ax.scatter(T[rows, 0], T[rows, 1], label=kind, color=colour, s=28)
far = int(np.argmax((T ** 2).sum(axis=1)))
ax.annotate(names[far], T[far], textcoords="offset points", xytext=(6, 6))
ax.set(xlabel=f"component 1 ({share[0]:.0%})", ylabel=f"component 2 ({share[1]:.0%})", title="40 pumps on two components")
ax.legend()
plt.show()

# %% [markdown]
# ## 5 · Which pump fits no group (3')

# %%
hp = [i for i, k in enumerate(kinds) if k == "high-pressure"]
centre = T[hp].mean(axis=0)
dist = np.sqrt(((T[hp] - centre) ** 2).sum(axis=1))
odd = names[hp[int(dist.argmax())]]
U.keep("d2_3", "odd", odd)
print("high-pressure pump farthest from the centre of its group:", odd, "at", np.round(T[names.index(odd)], 2))
print("its raw readings:   ", dict(zip(U.CHANNELS, X[names.index(odd)].tolist())))
print("high-pressure mean: ", dict(zip(U.CHANNELS, np.round(X[hp].mean(axis=0), 1).tolist())))
U.check(odd == "P22", "P22 stands apart")

# %% [markdown]
# **Look at.** Component 1 separates the high-pressure pumps from the rest: pressure, power and speed weigh
# on it with one sign, flow with the other. Component 2 is wear: running hours and vibration. P22 is a
# high-pressure pump far up on the wear axis: 41 thousand running hours, vibration 7.1 mm/s against a group
# mean near 3. Two components do **not** separate the intake pumps from the transfer pumps: that difference
# lives on component 3. A two-dimensional plot shows the two largest differences, not all of them.

# %% [markdown]
# ## ✱ Stretch · The same components from the singular value decomposition
#
# `np.linalg.svd(Z, full_matrices=False)` returns `Uz, s, Vt`. Show that `s ** 2 / (n - 1)` equals the
# eigenvalues, and that the first row of `Vt` is the first direction, up to its sign.

# %%
def stretch():
    # BEGIN SOLUTION
    Uz, s, Vt = np.linalg.svd(Z, full_matrices=False)
    print("s² / (n - 1):", np.round(s ** 2 / (len(Z) - 1), 4))
    print("eigenvalues: ", np.round(values, 4))
    print("first direction equal up to sign:", np.allclose(np.abs(Vt[0]), np.abs(V[:, 0])))
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. What does the entry (i, j) of a covariance matrix say?
#    <details><summary>Answer</summary>Whether channels i and j rise and fall together across the pumps (positive), in opposite ways (negative) or unrelatedly (near 0). The diagonal holds each channel's variance.</details>
# 2. The first two components carry 89% of the variance. What happened to the other 11%?
#    <details><summary>Answer</summary>It lies along the six directions the plot does not show. Here that includes the difference between intake and transfer pumps.</details>
# 3. Your neighbour's component 1 has every sign flipped. Who is wrong?
#    <details><summary>Answer</summary>Nobody. A direction and its opposite are the same line; the plot is mirrored and says the same thing.</details>
#
# ## Carry forward
#
# The capstone asks for exactly this analysis on the pumps of a second plant.
