# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 4.4 · Cross-entropy and sampling at two temperatures
#
# Day 4 · Session 4 (Probability inside models) · 25 min.
#
# Probability sits at both ends of a model. Going in, during training: the loss rewards a model for putting high probability on what actually happened. Coming out, during generation: a language model produces a probability for every possible next token and draws one. You compute the loss by hand and in code for three sets of predictions, then sample tokens at two temperatures from a given distribution. No model is called.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/fault_predictions.json` (eight failures with their true type and three sets of predicted probabilities) and `data/next_token.json` (six candidate tokens with scores written by hand). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: three cross-entropies, and a softmax at two temperatures (7')
# - [ ] 2 · Cross-entropy as a function (4')
# - [ ] 3 · Three sets of predictions: which is best, and why (5')
# - [ ] 4 · Softmax with a temperature (4')
# - [ ] 5 · Sample 1,000 tokens at two temperatures and compare (5')
# - [ ] ✱ Stretch · Find the temperature at which the top token is drawn half the time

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
# ## 1 · By hand: three cross-entropies and a softmax (7')
#
# **Cross-entropy.** A model gave the true outcome a probability p. Its loss on that case is -ln(p): zero when
# p = 1, large when p is small. Three cases, with p = 0.5, 0.9 and 0.1. Use ln(0.5) = -0.693,
# ln(0.9) = -0.105, ln(0.1) = -2.303. Compute the three losses and their mean.
#
# **Softmax.** A model produces a score for each option. Probabilities come from p_i = e^(s_i) / Σ e^(s_j).
# Three options have scores 2, 1 and 0. Use e² = 7.389, e = 2.718, e⁰ = 1.
# Compute the probability of the first option.
#
# **Temperature.** Divide every score by T before the softmax. With T = 2 the scores become 1, 0.5 and 0. Use
# e^0.5 = 1.649. Compute the probability of the first option again.
#
# ✏️ **Exercise** · Keys `loss_1`, `loss_2`, `loss_3`, `mean_loss`, `top_T1`, `top_T2`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"loss_1": 0.693, "loss_2": 0.105, "loss_3": 2.303, "mean_loss": 1.034, "top_T1": 0.665, "top_T2": 0.506}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None

# %% [markdown]
# ## 2 · Cross-entropy as a function (4')
#
# `P` holds one row of predicted probabilities per case, one column per class. `truth` holds the index of the
# true class of each case. `P[np.arange(len(truth)), truth]` picks, in each row, the probability given to the
# truth.
#
# ✏️ **Exercise** · Write `cross_entropy(P, truth)`: the mean of -ln of those probabilities (`np.log`).

# %%
def cross_entropy(P, truth):
    # BEGIN SOLUTION
    picked = P[np.arange(len(truth)), truth]
    return float(-np.log(picked).mean())
    # END SOLUTION


# %%
P_hand = np.array([[0.5, 0.5], [0.9, 0.1], [0.1, 0.9]])
try:
    ce_hand = cross_entropy(P_hand, np.array([0, 0, 0]))
except NotImplementedError:
    ce_hand = U.reference("d4_4", "ce_hand")
U.keep("d4_4", "ce_hand", ce_hand)
print(f"mean loss of the three hand cases: {ce_hand:.4f}")

# %% [markdown]
# ## 3 · Three sets of predictions (5')
#
# Eight failures at the plant, each of one of four types. Three models predicted the type of each as
# probabilities: **careful**, **hedged** and **confident**.

# %%
fp = U.js("fault_predictions.json")
truth = np.array(fp["truth"])
print("types:", fp["types"], "| true types:", [fp["types"][t] for t in truth])
ce, acc = {}, {}
for name, rows in fp["predictions"].items():
    P = np.array(rows)
    try:
        ce[name] = cross_entropy(P, truth)
    except NotImplementedError:
        ce[name] = U.reference("d4_4", f"ce_{name}")
    U.keep("d4_4", f"ce_{name}", ce[name])
    acc[name] = float((P.argmax(axis=1) == truth).mean())
U.table(["model", "top choice right", "cross-entropy"], [[k, acc[k], ce[k]] for k in ce], fmt="{:.3f}")
U.check(ce["careful"] < ce["hedged"] < ce["confident"], "careful is best; confident is worst")
U.check(abs(ce["hedged"] - np.log(4)) < 1e-9, "hedged, 0.25 on everything, scores ln(4) = 1.386: the loss of knowing nothing")
U.check(acc["confident"] > acc["hedged"], "confident is right more often than hedged and still has the higher loss")

# %% [markdown]
# **Look at.** The confident model picks the right type for five of eight failures, and its loss is the
# worst of the three. On the three it gets wrong it gave the truth a probability of 0.01, and -ln(0.01) is 4.6:
# three such cases outweigh five near-perfect ones. Cross-entropy punishes being confidently wrong far more
# than it rewards being confidently right. Training a model by lowering it teaches the model to keep its
# probabilities honest.
#
# The hedged model has no top choice at all: its 0.500 only means that taking the largest of four equal
# values picks the first type, bearing, which happens to be the truth in four of the eight failures.

# %% [markdown]
# ## 4 · Softmax with a temperature (4')
#
# ✏️ **Exercise** · Write `softmax(scores, T)`: divide the scores by `T`, take `np.exp`, divide by the sum.

# %%
def softmax(scores, T=1.0):
    # BEGIN SOLUTION
    e = np.exp(np.asarray(scores, dtype=float) / T)
    return e / e.sum()
    # END SOLUTION


# %%
try:
    top1, top2 = float(softmax([2, 1, 0], 1.0)[0]), float(softmax([2, 1, 0], 2.0)[0])
except NotImplementedError:
    top1, top2 = U.reference("d4_4", "tops")
U.keep("d4_4", "tops", [top1, top2])
U.hand_check(hand, {"loss_1": -np.log(0.5), "loss_2": -np.log(0.9), "loss_3": -np.log(0.1), "mean_loss": ce_hand,
                    "top_T1": top1, "top_T2": top2}, tol=0.002)

nt = U.js("next_token.json")
tokens, scores = nt["tokens"], nt["scores"]
T_LOW, T_HIGH = 0.5, 1.5
try:
    p_low, p_high, p_one = softmax(scores, T_LOW), softmax(scores, T_HIGH), softmax(scores, 1.0)
except NotImplementedError:
    p_low, p_high, p_one = U.reference("d4_4", "p_low"), U.reference("d4_4", "p_high"), U.reference("d4_4", "p_one")
U.keep("d4_4", "p_low", p_low), U.keep("d4_4", "p_high", p_high), U.keep("d4_4", "p_one", p_one)
print(f'context: "{nt["context"]} …"')
U.table(["token", "score", f"T = {T_LOW}", "T = 1", f"T = {T_HIGH}"],
        [[t, s, a, b, c] for t, s, a, b, c in zip(tokens, scores, p_low, p_one, p_high)], fmt="{:.3f}")
U.check(abs(p_low.sum() - 1) < 1e-9 and p_low[0] > p_one[0] > p_high[0], "a low temperature sharpens the distribution, a high one flattens it")

# %% [markdown]
# ## 5 · Sample 1,000 tokens at two temperatures (5')
#
# A language model does not output the most probable token. It **draws** one from the distribution: a
# categorical draw, as in lab 4.2. With a seed, the draws can be repeated.
#
# ✏️ **Exercise** · Write `sample_counts(p, n, rng)`: draw `n` token indices with
# `rng.choice(len(p), size=n, p=p)` and return how often each index came up
# (`np.bincount(draws, minlength=len(p))`).

# %%
def sample_counts(p, n, rng):
    # BEGIN SOLUTION
    draws = rng.choice(len(p), size=n, p=p)
    return np.bincount(draws, minlength=len(p))
    # END SOLUTION


# %%
N_DRAWS = 1000
rng = np.random.default_rng(U.SEED)
try:
    c_low, c_high = sample_counts(p_low, N_DRAWS, rng), sample_counts(p_high, N_DRAWS, rng)
except NotImplementedError:
    c_low, c_high = U.reference("d4_4", "c_low").astype(int), U.reference("d4_4", "c_high").astype(int)
U.keep("d4_4", "c_low", c_low), U.keep("d4_4", "c_high", c_high)
U.table(["token", f"drawn at T = {T_LOW}", "expected", f"drawn at T = {T_HIGH}", "expected "],
        [[t, int(a), N_DRAWS * pa, int(b), N_DRAWS * pb] for t, a, pa, b, pb in zip(tokens, c_low, p_low, c_high, p_high)], fmt="{:.0f}")
for name, c, p in [("low", c_low, p_low), ("high", c_high, p_high)]:
    se = np.sqrt(p * (1 - p) / N_DRAWS)
    U.check(np.all(np.abs(c / N_DRAWS - p) < 3.5 * se + 1e-9), f"{name} temperature: every observed share is within its sampling error of the probability")
rare = tokens.index("blue")
print(f'"blue" came up {int(c_low[rare])} times at T = {T_LOW} and {int(c_high[rare])} times at T = {T_HIGH}')
U.check(c_high[rare] > c_low[rare], "the high temperature lets the unlikely token through")

# %% [markdown]
# **Look at.** At T = 0.5 the model says "worn" most of the time: repeatable and dull. At T = 1.5 it spreads
# its draws and now and then says the bearing is "blue". Temperature changes no knowledge in the model, only
# how the same scores are turned into a draw. And the counts match the probabilities within the sampling
# error of 1,000 draws: the law of large numbers of lab 4.3, on tokens.

# %% [markdown]
# ## ✱ Stretch · Half the time
#
# Find the temperature at which the top token "worn" has probability 0.5. The probability falls as T rises,
# so halve an interval: start with T between 0.1 and 5, test the middle, keep the half that contains the
# answer, repeat 40 times.

# %%
def stretch():
    # BEGIN SOLUTION
    lo, hi = 0.1, 5.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if softmax(scores, mid)[0] > 0.5:
            lo = mid
        else:
            hi = mid
    print(f"T = {lo:.3f} gives P(worn) = {softmax(scores, lo)[0]:.3f}")
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. A model gives the true class a probability of 0.01. What is its loss on that case, and why so large?
#    <details><summary>Answer</summary>-ln(0.01) = 4.6. The loss grows without limit as the probability given to the truth goes to zero: confident mistakes are punished hardest.</details>
# 2. What does a temperature below 1 do to the distribution?
#    <details><summary>Answer</summary>It stretches the gaps between scores before the softmax, so the top tokens gain probability and the rare ones lose it.</details>
# 3. Two runs of a language model with the same prompt give different answers. Which idea of today explains it, and which makes it repeatable?
#    <details><summary>Answer</summary>Each token is a random draw from a distribution. A fixed seed, or a temperature near zero, makes the run repeatable.</details>
#
# ## Carry forward
#
# FN-105 shows where the scores come from. The loss you computed here is the one its models are trained on,
# with the gradient descent of Day 3.
