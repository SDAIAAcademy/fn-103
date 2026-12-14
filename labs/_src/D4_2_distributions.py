# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 4.2 · Which distribution fits
#
# Day 4 · Session 2 (Independence and distributions) · 25 min.
#
# The maintenance lead has a year of daily failure counts and the instrumentation engineer has 2,000 readings of a pressure transmitter against a reference gauge. Before either can be simulated, each needs a model: a distribution. You check one independence assumption and compute a few probabilities by hand, match each data set to a candidate, and check the match by simulating from it.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/failures_daily.csv` (365 daily counts of pump failures) and `data/pressure_noise.csv` (2,000 reading errors in bar). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: independence, "at least one", three Poisson probabilities (7')
# - [ ] 2 · The fingerprint, and "at least one" at the plant (5')
# - [ ] 3 · Three candidates for the counts, compared with the data (6')
# - [ ] 4 · Sensor noise: normal or uniform (4')
# - [ ] 5 · Simulate a year from the chosen model and compare (3')
# - [ ] ✱ Stretch · Fault types as a categorical distribution: simulate a year of them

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
import math
np.set_printoptions(precision=4, suppress=True)
print("mode:", U.MODE)

# %% [markdown]
# ## 1 · By hand: an independence check, "at least one", three Poisson probabilities (7')
#
# **Independence.** Pumps P07 and P08 share one power feed. Over 400 days, P07 tripped on 40 days, P08 on
# 40 days, and both on the same day on 16 days. If the two were independent, on what share of days would
# both trip? What is P(P08 trips | P07 trips) in the log?
#
# **Poisson.** A count of rare events over a period, with an average of λ per period, has
# P(k events) = e^(-λ) × λ^k / k!. Take λ = 0.8 failures a day and use e^(-0.8) = 0.449.
# Compute P(0), P(1) and P(2). (Recall 0! = 1, 1! = 1, 2! = 2.)
#
# **Binomial.** Three pumps, each fails on a given day with probability 0.1, independently. What is the
# probability that none fails? That at least one fails?
#
# ✏️ **Exercise** · Keys `both_if_independent`, `p08_given_p07`, `p0`, `p1`, `p2`, `none_of_three`, `at_least_one`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"both_if_independent": 0.01, "p08_given_p07": 0.40,
            "p0": 0.449, "p1": 0.359, "p2": 0.144, "none_of_three": 0.729, "at_least_one": 0.271}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None

# %% [markdown]
# ## 2 · Failure counts: the fingerprint and "at least one" at the plant (5')
#
# ✏️ **Exercise** · Write `fingerprint(counts)`: return the mean, the variance (`counts.var()`) and the share
# of days with no failure, as a tuple of three numbers.

# %%
counts = U.failures_daily()
print("first 20 days:", counts[:20], "| days:", len(counts))


def fingerprint(counts):
    # BEGIN SOLUTION
    return float(counts.mean()), float(counts.var()), float((counts == 0).mean())
    # END SOLUTION


# %%
try:
    mean, var, share0 = fingerprint(counts)
except NotImplementedError:
    mean, var, share0 = U.reference("d4_2", "fingerprint")
U.keep("d4_2", "fingerprint", [mean, var, share0])
print(f"mean {mean:.3f} | variance {var:.3f} | days with no failure {share0:.1%}")
U.check(abs(var / mean - 1) < 0.15, "the variance is close to the mean: the fingerprint of a Poisson count")

# %% [markdown]
# The plant has 40 pumps, so each fails on a given day with probability p = mean / 40. On what share of days
# does **at least one** fail? "None fails" needs all 40 to survive.
#
# ✏️ **Exercise** · Write `at_least_one(p, n)`: the probability that at least one of `n` independent pumps,
# each failing with probability `p`, fails. Use the complement.

# %%
def at_least_one(p, n):
    # BEGIN SOLUTION
    return 1 - (1 - p) ** n
    # END SOLUTION


# %%
try:
    model_any = at_least_one(mean / 40, 40)
except NotImplementedError:
    model_any = U.reference("d4_2", "model_any")
U.keep("d4_2", "model_any", model_any)
U.table(["days with at least one failure", "share"],
        [["observed in the plant's year", 1 - share0], ["1 - (1 - p)^40, independent pumps", model_any],
         ["40 × p, adding the chances", 40 * (mean / 40)]], fmt="{:.3f}")
U.check(abs(model_any - (1 - share0)) < 0.03 and mean - (1 - share0) > 0.2, "the complement matches the plant's year; adding the chances does not")

# %% [markdown]
# ## 3 · Three candidates for the counts (6')
#
# ✏️ **Exercise** · Write `poisson(k, lam)`: the formula of step 1, with `math.exp` and `math.factorial`.

# %%
def poisson(k, lam):
    # BEGIN SOLUTION
    return math.exp(-lam) * lam ** k / math.factorial(k)
    # END SOLUTION


def binomial(k, n, p):
    """k failures among n pumps that each fail with probability p."""
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def normal_bin(k, mu, sigma):
    """A normal curve with the same mean and spread, cut into bins around each whole number."""
    cdf = lambda x: 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))
    return cdf(k + 0.5) - cdf(k - 0.5)


# %%
try:
    pois = [poisson(k, mean) for k in range(6)]
    hand_code = {"p0": poisson(0, 0.8), "p1": poisson(1, 0.8), "p2": poisson(2, 0.8)}
except NotImplementedError:
    pois, hand_code = U.reference("d4_2", "pois"), U.reference("d4_2", "hand_code")
U.keep("d4_2", "pois", pois), U.keep("d4_2", "hand_code", hand_code)
U.hand_check(hand, {"both_if_independent": (40 / 400) * (40 / 400), "p08_given_p07": 16 / 40, **hand_code,
                    "none_of_three": binomial(0, 3, 0.1), "at_least_one": 1 - binomial(0, 3, 0.1)}, tol=0.002)

observed = np.bincount(counts, minlength=6)[:6] / len(counts)
binom = [binomial(k, 40, mean / 40) for k in range(6)]
norm = [normal_bin(k, mean, math.sqrt(var)) for k in range(6)]
U.table(["failures in a day", "observed", "Poisson", "binomial, 40 pumps", "normal"],
        [[k, observed[k], pois[k], binom[k], norm[k]] for k in range(6)], fmt="{:.3f}")
gap = {name: float(np.abs(observed - np.array(p)).sum()) for name, p in [("Poisson", pois), ("binomial", binom), ("normal", norm)]}
U.keep("d4_2", "gap", gap)
print("total gap to the observed shares:", {k: round(v, 3) for k, v in gap.items()})
print(f"the normal candidate also puts {normal_bin(-1, mean, math.sqrt(var)) + normal_bin(-2, mean, math.sqrt(var)):.1%} of days below zero failures")
U.check(gap["Poisson"] < gap["normal"] / 2 and gap["binomial"] < gap["normal"] / 2, "Poisson and binomial fit; the normal curve does not")

# %% [markdown]
# **Look at.** Poisson and binomial agree with each other to two decimals: 40 pumps that each fail rarely
# *is* a count of rare events, and the Poisson is the simpler description (one number, λ). The normal curve
# has the right mean and spread and the wrong shape: it is symmetric, the counts are not, and it gives real
# weight to a negative number of failures.

# %% [markdown]
# ## 4 · Sensor noise: normal or uniform (4')
#
# The 2,000 errors of the pressure transmitter are measurements, not counts. Two candidates with the same
# mean and spread: a **normal** curve (most errors small, a few large) and a **uniform** one (every error
# within a band equally likely). They differ in how much lies within one and two standard deviations:
# normal 68.3% and 95.4%, uniform 57.7% and 100%.
#
# ✏️ **Exercise** · Write `within(x, k)`: the share of values of `x` that lie less than `k` standard
# deviations from their mean.

# %%
noise = U.pressure_noise()


def within(x, k):
    # BEGIN SOLUTION
    return float((np.abs(x - x.mean()) < k * x.std()).mean())
    # END SOLUTION


# %%
try:
    w1, w2 = within(noise, 1), within(noise, 2)
except NotImplementedError:
    w1, w2 = U.reference("d4_2", "within")
U.keep("d4_2", "within", [w1, w2])
print(f"mean {noise.mean():.4f} bar | standard deviation {noise.std():.4f} bar")
U.table(["", "within 1 sd", "within 2 sd"], [["observed", w1, w2], ["normal", 0.683, 0.954], ["uniform", 0.577, 1.0]], fmt="{:.3f}")
U.check(abs(w1 - 0.683) < 0.03 and abs(w2 - 0.954) < 0.02, "the noise matches the normal curve, not the uniform one")

# %% [markdown]
# ## 5 · Simulate a year from the chosen model (3')
#
# A model that fits should produce years that look like the real one.
#
# ✏️ **Exercise** · Write `simulate_year(lam, rng)`: 365 daily counts from `rng.poisson`.

# %%
def simulate_year(lam, rng):
    # BEGIN SOLUTION
    return rng.poisson(lam, 365)
    # END SOLUTION


# %%
rng = np.random.default_rng(U.SEED)
try:
    year = simulate_year(mean, rng)
    zero_shares = np.array([(simulate_year(mean, rng) == 0).mean() for _ in range(U.pick(1000, 200))])
except NotImplementedError:
    year, zero_shares = U.reference("d4_2", "year").astype(int), U.reference("d4_2", "zero_shares")
U.keep("d4_2", "year", year), U.keep("d4_2", "zero_shares", np.round(zero_shares, 4))
U.table(["", "mean", "variance", "days with none", "worst day"],
        [["the plant's year", mean, var, share0, int(counts.max())],
         ["one simulated year", float(year.mean()), float(year.var()), float((year == 0).mean()), int(year.max())]], fmt="{:.3f}")
lo, hi = np.quantile(zero_shares, [0.025, 0.975])
print(f"share of days with no failure across {len(zero_shares)} simulated years: from {lo:.3f} to {hi:.3f} for 95% of them")
U.check(lo < share0 < hi, "the plant's own share lies inside what the model produces")

# %% [markdown]
# **Look at.** One simulated year never equals the real one, and two simulated years differ from each other.
# The right question is whether the real year looks like *a typical member* of the simulated ones. Here it
# does. That is what "check by simulation" means.

# %% [markdown]
# ## ✱ Stretch · Fault types as a categorical distribution
#
# `U.js("fault_types.json")` gives four fault types and their probabilities: a **categorical** distribution.
# Draw the types of 300 failures with `rng.choice(types, size=300, p=probabilities)` and compare the counts
# with 300 times each probability.

# %%
def stretch():
    # BEGIN SOLUTION
    ft = U.js("fault_types.json")
    draws = np.random.default_rng(U.SEED).choice(ft["types"], size=300, p=ft["probabilities"])
    for t, p in zip(ft["types"], ft["probabilities"]):
        print(f"{t:<11} drawn {int((draws == t).sum()):>3}   expected {300 * p:.0f}")
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. Two pumps each trip on 10% of days and trip together on 4%. Are they independent?
#    <details><summary>Answer</summary>No. Independent pumps would trip together on 0.10 × 0.10 = 1% of days; four times that points to a shared cause.</details>
# 2. A count has mean 0.8 and variance 0.84. Which distribution do you try first, and why?
#    <details><summary>Answer</summary>Poisson: a count of rare events has its variance equal to its mean.</details>
# 3. Why is the normal curve a poor model for failures per day, though it has the right mean and spread?
#    <details><summary>Answer</summary>The counts are whole numbers, cannot be negative and are skewed towards zero. The normal curve is symmetric and puts weight below zero.</details>
# 4. A simulated year has 170 days without failure; the real year has 162. Has the model failed?
#    <details><summary>Answer</summary>No. Simulated years vary. The real value must lie inside the range the model produces, and it does.</details>
#
# ## Carry forward
#
# Lab 4.3 simulates downtime from the Poisson model of failures you just checked.
