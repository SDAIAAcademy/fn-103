# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Capstone · A short analysis of Al-Sadaf Desalination Plant
#
# Al-Sadaf is a second synthetic plant, with its own pumps, its own energy curve and its own alarm. Your
# analysis has three parts, one per strand of the course. Each result stands beside a **hand check** within
# a tolerance you state, and each part ends with two or three sentences of interpretation for the plant's
# manager.
#
# | Part | What you hand in | The lab that taught it |
# |---|---|---|
# | 1 · Principal components | The share of variance of the first two components, a plot of the pumps, the pump that stands apart and why | 2.3 |
# | 2 · A gradient-descent fit | The energy curve a + b × flow² fitted by gradient descent, three loss curves with a reading of each, a finite-difference check of your gradient | 3.1 to 3.3 |
# | 3 · An alarm estimate | P(fault given alarm) by Bayes rule and by a seeded simulation with its standard error | 4.1, 4.3 |
#
# **Rules.** You may use an assistant for the code of this notebook. The hand checks are your own, and so is
# the oral check: ten minutes in which you walk through the notebook and rework one step with numbers the
# assessor gives you, without an assistant. Fix a seed, so that a second run prints the same numbers. Copy
# this notebook into your own public repository together with `marjan.py` and the three data files, commit
# as you go (the run history is part of the submission), and write a README that says how to run it.
#
# **Scoring.** Correctness 35, hand checks 20, interpretation 25, reproducibility 20.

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

SEED = 2027          # choose your own and keep it
rng = np.random.default_rng(SEED)

# %% [markdown]
# ## The data

# %%
names, kinds, X = U.pumps("capstone/sadaf_pumps.csv")
d = U.daily("capstone/sadaf_daily.csv")
alarm = U.js("capstone/sadaf_alarm.json")
print("pumps:", X.shape, "| channels:", U.CHANNELS)
print("kinds:", {k: kinds.count(k) for k in sorted(set(kinds))})
print("days:", len(d["flow"]), "| flow from", d["flow"].min(), "to", d["flow"].max(), "thousand cubic metres a day")
print("alarm:", {k: v for k, v in alarm.items() if k.endswith("rate")})

# %% [markdown]
# ## Part 1 · Principal components of the pumps
#
# Scale the eight channels, form the covariance matrix, find its eigenvectors, project the pumps on the
# first two and plot them.
#
# **Hand check.** Choose two channels and four pumps, centre them by hand, and compute the 2 by 2 covariance
# matrix on paper. Compare with the same four rows in code, and state your tolerance.
#
# **Interpretation.** What do the first two components separate? Which pump stands apart, and which of its
# readings explain it?

# %%
# Your code for part 1

# %% [markdown]
# ## Part 2 · The energy curve by gradient descent
#
# Fit energy ≈ a + b × flow² by gradient descent on the mean squared residual. Scale the input first. Run
# three learning rates, plot the three loss curves and write one sentence on what each shows. Report a and b
# in the plant's units.
#
# **Hand check.** For one day of your choice and a starting (a, b) of your choice, draw the computational
# graph, pass values forward and partial derivatives backward on paper, and compare both partial derivatives
# with central differences in code. Also compare your fitted a and b with the normal equations.
#
# **Interpretation.** What does one more thousand cubic metres a day cost at a low flow and at a high flow?

# %%
# Your code for part 2

# %% [markdown]
# ## Part 3 · What the alarm means
#
# From the three stated rates, compute P(fault given alarm) by Bayes rule. Then simulate pump-days with your
# seed and estimate the same probability with its standard error. Show that the error shrinks as the number
# of simulated pump-days grows, at three sizes.
#
# **Hand check.** The table of 10,000 pump-days in four boxes, on paper.
#
# **Interpretation.** Two sentences for the plant's manager: what an alarm can support, and what it cannot.

# %%
# Your code for part 3

# %% [markdown]
# ## Hand checks, side by side
#
# Fill in one row per hand check: what you computed, your hand value, the code's value, your tolerance.

# %%
hand_checks = [
    # ("covariance of flow and pressure, four pumps", hand value, code value, tolerance),
]
for what, by_hand, by_code, tol in hand_checks:
    U.check(abs(by_hand - by_code) <= tol, f"{what}: by hand {by_hand}, by code {by_code:.4f}, tolerance {tol}")
print(len(hand_checks), "hand checks recorded")
