# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 4.3 · Expected monthly downtime with error bars
#
# Day 4 · Session 3 (Expectation and Monte Carlo error) · 25 min.
#
# The plant manager budgets for downtime: the hours pumps stand still for repair in a month. You compute the expected value by hand from the failure model, then estimate it by simulation at three sample sizes, each with an error bar, and watch the error shrink with the square root of the sample size.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/downtime_model.json`: 0.8 failures a day on average (Poisson), 30 days, and three possible repair times with their probabilities. Nothing from lab 4.2 is needed. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: expected repair time, its variance, expected monthly downtime (7')
# - [ ] 2 · Simulate one month of failures and repairs (5')
# - [ ] 3 · Estimate and standard error at three sample sizes (6')
# - [ ] 4 · Error bars beside the analytic value: one plot (4')
# - [ ] 5 · The error against the sample size: the square-root law (3')
# - [ ] ✱ Stretch · Plot the estimates of 500 repeated runs and compare their spread with the error bar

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
# ## 1 · By hand: expected repair time and monthly downtime (7')
#
# One failure takes 2 hours with probability 0.5, 6 hours with probability 0.3, or 12 hours with
# probability 0.2.
#
# 1. The **expectation** is the average over many failures: E[X] = Σ value × probability. Compute it.
# 2. The **variance** is E[X²] - (E[X])². Compute E[X²] = Σ value² × probability, then the variance.
# 3. A month has 30 days with 0.8 failures a day on average. What is the expected downtime in a month?
#
# ✏️ **Exercise** · Keys `mean_repair`, `mean_square`, `var_repair`, `monthly`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"mean_repair": 5.2, "mean_square": 41.6, "var_repair": 14.56, "monthly": 124.8}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
m = U.js("downtime_model.json")
HOURS, PROBS = np.array(m["repair_hours"], dtype=float), np.array(m["repair_probabilities"])
RATE, DAYS = m["failures_per_day"], m["days"]
TRUE = DAYS * RATE * (HOURS @ PROBS)
U.hand_check(hand, {"mean_repair": HOURS @ PROBS, "mean_square": HOURS ** 2 @ PROBS,
                    "var_repair": HOURS ** 2 @ PROBS - (HOURS @ PROBS) ** 2, "monthly": TRUE})

# %% [markdown]
# **Look at.** The expectation is a dot product: values times probabilities. 124.8 hours is the average over
# many months. No single month has to come out at 124.8, and the hand calculation says nothing about how far
# off a month can be. The simulation will.

# %% [markdown]
# ## 2 · Simulate one month (5')
#
# ✏️ **Exercise** · Write `simulate_month(rng)`. Draw the number of failures of the month,
# `rng.poisson(RATE * DAYS)`. Draw that many repair times with `rng.choice(HOURS, size=..., p=PROBS)`. Return
# their sum.

# %%
def simulate_month(rng):
    # BEGIN SOLUTION
    failures = rng.poisson(RATE * DAYS)
    return float(rng.choice(HOURS, size=failures, p=PROBS).sum())
    # END SOLUTION


# %%
rng = np.random.default_rng(U.SEED)
try:
    five = [simulate_month(rng) for _ in range(5)]
except NotImplementedError:
    five = U.reference("d4_3", "five")
U.keep("d4_3", "five", five)
print("five simulated months, hours of downtime:", five)
U.check(all(40 < v < 260 for v in five) and len(set(five)) > 1, "months differ from each other, around 125 hours")

# %% [markdown]
# ## 3 · Estimate and standard error at three sample sizes (6')
#
# The **Monte Carlo estimate** of the expectation is the mean of N simulated months. Its **standard error**
# is the standard deviation of the months divided by √N: how far the estimate typically lands from the truth.
#
# ✏️ **Exercise** · Write `estimate(n, rng)`: simulate `n` months, return `(mean, standard error)`. Use
# `np.std(months, ddof=1)`.

# %%
def estimate(n, rng):
    # BEGIN SOLUTION
    months = np.array([simulate_month(rng) for _ in range(n)])
    return float(months.mean()), float(np.std(months, ddof=1) / np.sqrt(n))
    # END SOLUTION


# %%
SIZES = [100, 1_000, 10_000]
rng = np.random.default_rng(U.SEED)
results = []
for n in SIZES:
    try:
        est, se = estimate(n, rng)
    except NotImplementedError:
        est, se = U.reference("d4_3", f"est_{n}")
    U.keep("d4_3", f"est_{n}", [est, se])
    results.append([n, est, se, est - 1.96 * se, est + 1.96 * se])
U.table(["months simulated", "estimate", "standard error", "low", "high"], results, fmt="{:.2f}")
print(f"analytic value: {TRUE:.1f}")
U.check(all(abs(r[1] - TRUE) < 3 * r[2] for r in results), "each estimate is within three standard errors of the analytic value")

# %% [markdown]
# ## 4 · Error bars beside the analytic value (4')

# %%
plt = U.plt()
fig, ax = plt.subplots()
xs = range(len(SIZES))
ax.errorbar(xs, [r[1] for r in results], yerr=[1.96 * r[2] for r in results], fmt="o", capsize=6)
ax.axhline(TRUE, color="grey", linestyle="--", label=f"analytic value {TRUE:.1f}")
ax.set_xticks(list(xs), [f"{n:,} months" for n in SIZES])
ax.set(ylabel="expected monthly downtime, hours", title="Three estimates, each with a bar of ±1.96 standard errors")
ax.legend()
plt.show()
covered = sum(r[3] < TRUE < r[4] for r in results)
U.keep("d4_3", "covered", covered)
print(f"{covered} of 3 bars contain the analytic value")

# %% [markdown]
# **Look at.** A bar of ±1.96 standard errors contains the true value in about 95 runs of 100. So with three
# bars it is normal for one to miss now and then: that is what 95% means, not a bug. Change the seed and
# see. An estimate without its bar says nothing about how much to trust it.

# %% [markdown]
# ## 5 · The square-root law (3')

# %%
U.table(["months N", "standard error", "standard error × √N"], [[r[0], r[2], r[2] * np.sqrt(r[0])] for r in results], fmt="{:.3f}")
ratio = results[0][2] / results[2][2]
U.keep("d4_3", "ratio", ratio)
sd_month = np.sqrt(RATE * DAYS * (HOURS ** 2 @ PROBS))
print(f"100 times the months made the error {ratio:.1f} times smaller. One month's standard deviation, analytically: {sd_month:.1f} hours")
U.check(7 < ratio < 14, "a hundred times the sample, about ten times less error: the error shrinks with √N")

# %% [markdown]
# **Look at.** The last column is nearly constant: it is the spread of a single month, about 32 hours. The
# error of the mean is that spread divided by √N. To halve the error you need **four** times the sample; for
# one more digit, a hundred times. This is the **law of large numbers** with a speed attached.

# %% [markdown]
# ## ✱ Stretch · Is the error bar honest?
#
# Run `estimate(100, rng)` 500 times. Compute the standard deviation of the 500 estimates and compare it with
# a typical standard error from step 3 for N = 100. Then plot a histogram of the 500 estimates: what shape
# does it have?

# %%
def stretch():
    # BEGIN SOLUTION
    rng = np.random.default_rng(U.SEED + 1)
    runs = np.array([estimate(100, rng) for _ in range(U.pick(500, 100))])
    print(f"spread of the estimates: {runs[:, 0].std():.2f} | mean of their standard errors: {runs[:, 1].mean():.2f}")
    print(f"share of runs whose bar contains {TRUE:.1f}: {np.mean(np.abs(runs[:, 0] - TRUE) < 1.96 * runs[:, 1]):.1%}")
    plt = U.plt()
    plt.hist(runs[:, 0], bins=25)
    plt.show()
    # The histogram is bell-shaped although one month's downtime is not: the central limit theorem.
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. An estimate from 400 simulated months has a standard error of 1.6 hours. How many months for 0.8?
#    <details><summary>Answer</summary>1,600: four times the sample halves the error.</details>
# 2. What does the standard error of a Monte Carlo estimate measure?
#    <details><summary>Answer</summary>How far the estimate typically lands from the true expectation, because of the finite number of simulated cases. Not how far a single month is from the mean.</details>
# 3. The expected downtime is 124.8 hours. May the plant manager plan for exactly that every month?
#    <details><summary>Answer</summary>No. A single month has a standard deviation of about 32 hours: months between 60 and 190 hours are ordinary.</details>
#
# ## Carry forward
#
# The capstone asks for an estimate with its error bar. Report both numbers, always.
