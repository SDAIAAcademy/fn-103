# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 1.1 · Cosine similarity, by hand and for 40 pumps
#
# Day 1 · Session 1 (Vectors and similarity) · 25 min.
#
# The maintenance lead of a seawater desalination plant (the case organisation) asks which pumps behave alike. You answer first for three small profiles on paper, then for all 40 pumps with one matrix product, and you find out why the eight channels must be put on one scale first.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/pumps.csv`: 40 pumps, eight channels each, generated with a fixed seed. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: dot products, norms and cosines of three profiles (H1, H2) (7')
# - [ ] 2 · The same three in array code, checked against your hand values (4')
# - [ ] 3 · A cosine function for any two vectors (4')
# - [ ] 4 · All 40 pumps: a 40 by 40 similarity matrix in one product (6')
# - [ ] 5 · Raw units against scaled channels: which pumps look alike (4')
# - [ ] ✱ Stretch · Find the pair that cosine calls identical and distance calls far apart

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
# ### Arrays in five lines
#
# A Python list holds values in order. From here on a list of numbers becomes a NumPy **array**, which does arithmetic on all
# its entries at once.
#
# ```python
# a = np.array([2, 2, 1])      # a vector with 3 entries; a.shape is (3,)
# a * 2                        # every entry times 2
# a + a                        # entry by entry
# a @ a                        # the dot product: 2*2 + 2*2 + 1*1 = 9
# np.sqrt(a @ a)               # the norm (the length) of a: 3.0
# ```

# %% [markdown]
# ## 1 · By hand: three profiles (7')
#
# Three pumps, three channels each (flow, pressure, vibration), already on a common scale:
#
# | Pump | flow | pressure | vibration |
# |---|---|---|---|
# | A | 2 | 2 | 1 |
# | B | 4 | 4 | 2 |
# | C | 2 | -1 | 2 |
#
# **H1.** Compute the dot products A·B and A·C.
# **H2.** Compute the norms of A, B and C, then the cosines: cos(A, B) = A·B / (|A| |B|), and the same for
# (A, C) and (B, C).
#
# On paper, no code, no assistant. Then type your answers into `my_hand_answers`, to three decimals.
#
# ✏️ **Exercise** · Return a dictionary with the keys `dot_AB`, `dot_AC`, `norm_A`, `norm_B`, `norm_C`,
# `cos_AB`, `cos_AC`, `cos_BC`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"dot_AB": 18, "dot_AC": 4, "norm_A": 3, "norm_B": 6, "norm_C": 3,
            "cos_AB": 1.0, "cos_AC": 0.444, "cos_BC": 0.444}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None

# %% [markdown]
# ## 2 · The same three in array code (4')
#
# The cell below computes every quantity of step 1 and compares it with your hand value. A cross means one
# of the two is wrong: find out which before you go on.

# %%
A = np.array([2, 2, 1])
B = np.array([4, 4, 2])
C = np.array([2, -1, 2])

norm = lambda v: np.sqrt(v @ v)
computed = {
    "dot_AB": A @ B, "dot_AC": A @ C,
    "norm_A": norm(A), "norm_B": norm(B), "norm_C": norm(C),
    "cos_AB": A @ B / (norm(A) * norm(B)),
    "cos_AC": A @ C / (norm(A) * norm(C)),
    "cos_BC": B @ C / (norm(B) * norm(C)),
}
U.hand_check(hand, computed, tol=0.002)

# %% [markdown]
# **Look at.** B is A doubled: twice the flow, twice the pressure, twice the vibration. The cosine calls them
# identical (1.0). The distance between them, |A - B|, is 3: as far apart as A and C nearly are
# (|A - C| is 3.16). Cosine compares the *shape* of a profile and ignores its size.

# %% [markdown]
# ## 3 · A cosine function (4')
#
# ✏️ **Exercise** · Write `cosine(a, b)` for two vectors of the same length. Use `@` and `np.sqrt`; no loop.

# %%
def cosine(a, b):
    # BEGIN SOLUTION
    return (a @ b) / (np.sqrt(a @ a) * np.sqrt(b @ b))
    # END SOLUTION


# %%
# Check, with a safety net: the cells below still run when the exercise is not done yet
try:
    cos_ac = float(cosine(A, C))
except NotImplementedError:
    cos_ac = U.reference("d1_1", "cos_ac")
U.keep("d1_1", "cos_ac", cos_ac)
U.check(abs(cos_ac - 4 / 9) < 1e-12, f"cosine(A, C) = {cos_ac:.4f}, the hand value 4/9")

# %% [markdown]
# ## 4 · All 40 pumps in one product (6')
#
# `Z` holds the 40 pumps, one row each, eight channels, every channel **scaled**: its mean subtracted, divided
# by its standard deviation (step 5 shows why). Its shape is (40, 8).
#
# If every row is divided by its own norm, the dot product of two rows *is* their cosine. And `R @ R.T`
# computes the dot product of every row with every row at once.
#
# **Predict before you run:** what is the shape of `R @ R.T` when `R` is (40, 8)?
#
# ✏️ **Exercise** · Write `similarity_matrix(Z)`: divide each row by its norm, then one matrix product. The
# norms of all rows: `np.sqrt((Z * Z).sum(axis=1, keepdims=True))`, of shape (40, 1).

# %%
names, kinds, X = U.pumps()
Z = U.scaled(X)
print("X:", X.shape, "| channels:", U.CHANNELS)


def similarity_matrix(Z):
    # BEGIN SOLUTION
    R = Z / np.sqrt((Z * Z).sum(axis=1, keepdims=True))
    return R @ R.T
    # END SOLUTION


# %%
try:
    S = similarity_matrix(Z)
except NotImplementedError:
    S = U.reference("d1_1", "S")
U.keep("d1_1", "S", np.round(S, 6))
U.check(S.shape == (40, 40), f"shape {S.shape}: one cosine for every pair of pumps")
U.check(np.allclose(np.diag(S), 1), "every pump has cosine 1 with itself")
U.check(np.allclose(S, S.T), "the matrix is symmetric: cos(a, b) = cos(b, a)")
one_pair = (Z[0] @ Z[1]) / (np.sqrt(Z[0] @ Z[0]) * np.sqrt(Z[1] @ Z[1]))
U.check(abs(S[0, 1] - one_pair) < 1e-6, f"entry [0, 1] = {S[0, 1]:.4f}, the cosine of P01 and P02 computed alone")

# The most similar other pump of each pump: the largest entry of its row, the diagonal aside
S_other = S - 2 * np.eye(40)
nearest = S_other.argmax(axis=1)
for i in [0, 14, 21, 30]:
    print(f"{names[i]} ({kinds[i]:<13}) is most like {names[nearest[i]]} ({kinds[nearest[i]]}), cosine {S[i, nearest[i]]:.3f}")
same_kind = np.mean([kinds[i] == kinds[nearest[i]] for i in range(40)])
print(f"nearest pump is of the same kind for {same_kind:.0%} of the pumps")

# %% [markdown]
# ## 5 · Raw units against scaled channels (4')
#
# What if you skip the scaling and use the raw table `X`, where speed is in the thousands and vibration is
# about 3?

# %%
def cos_matrix(M):
    R = M / np.sqrt((M * M).sum(axis=1, keepdims=True))
    return R @ R.T

S_raw = cos_matrix(X)
off = ~np.eye(40, dtype=bool)
print(f"raw units:       cosines from {S_raw[off].min():.3f} to {S_raw[off].max():.3f}")
print(f"scaled channels: cosines from {S[off].min():.3f} to {S[off].max():.3f}")
print("P01 in raw units:", dict(zip(U.CHANNELS, X[0].tolist())))
raw_range = float(S_raw[off].min())
U.keep("d1_1", "raw_min", raw_range)
U.check(S_raw[off].min() > 0.7 and S[off].min() < -0.5,
        "in raw units every pair looks alike; scaled, the cosines use the whole range")

# %% [markdown]
# **Look at.** In raw units every cosine is positive and high: speed, flow and power are large numbers for
# every pump, so all profiles point roughly the same way. A dot product adds the products channel by channel,
# and the channel with the largest numbers decides the sum. After scaling, each channel counts the same and a
# profile says how a pump differs from the average pump.

# %% [markdown]
# ## ✱ Stretch · Alike by cosine, far by distance
#
# Among the pairs with a scaled cosine above 0.8, find the pair that is farthest apart by distance
# (`np.sqrt(((Z[i] - Z[j]) ** 2).sum())`). Which pump is in it, and what does that say about that pump?

# %%
def stretch():
    # BEGIN SOLUTION
    best = max(((np.sqrt(((Z[i] - Z[j]) ** 2).sum()), i, j) for i in range(40) for j in range(i) if S[i, j] > 0.8))
    print(f"{names[best[1]]} and {names[best[2]]}: cosine {S[best[1], best[2]]:.3f}, distance {best[0]:.2f}")
    # P22 looks like the other high-pressure pumps, only more so: the same shape, a larger size.
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. Pump B reads exactly three times pump A on every channel. What is their cosine?
#    <details><summary>Answer</summary>1. Multiplying a vector by a positive number changes its length, not its direction.</details>
# 2. `R` has shape (40, 8). What is the shape of `R @ R.T`, and of `R.T @ R`?
#    <details><summary>Answer</summary>(40, 40): pump against pump. And (8, 8): channel against channel.</details>
# 3. Why scale the channels before a cosine?
#    <details><summary>Answer</summary>The dot product is a sum over channels, so the channel with the largest numbers decides it. Scaling gives each channel the same weight.</details>
#
# ## Carry forward
#
# `U.scaled(X)` is the scaling you used here. Lab 1.2 builds it yourself as a matrix; lab 2.3 finds the
# directions along which the 40 pumps differ most.
