# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 4.1 · What an alarm means, by hand and by simulation
#
# Day 4 · Session 1 (Conditional probability and base rates) · 25 min.
#
# The supplier of the vibration alarm states that it detects 95% of faults and raises a false alarm on 4% of healthy pump-days. The plant manager asks the question that matters: when the alarm goes off, how likely is a real fault? You answer by counting on paper, by Bayes rule, by a seeded simulation with its error, and against the plant's own alarm log. Then you write what the alarm can and cannot support.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/alarm_rates.json` (the three stated rates) and `data/alarm_log.csv` (one year of 40 pumps: fault and alarm per pump-day). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: 10,000 pump-days in four boxes, then Bayes rule (7')
# - [ ] 2 · Bayes rule as a function (3')
# - [ ] 3 · A seeded simulation of pump-days, with its standard error (7')
# - [ ] 4 · Hand, simulation and the plant's own alarm log, side by side (4')
# - [ ] 5 · Two sentences for the plant manager (4')
# - [ ] ✱ Stretch · Find the false-alarm rate at which an alarm is right half the time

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
# ## 1 · By hand: 10,000 pump-days in four boxes (7')
#
# The three stated rates, per pump per day:
#
# - **fault rate**: a pump has a fault on 1% of days;
# - **detection rate**: on a day with a fault, the alarm goes off 95% of the time;
# - **false-alarm rate**: on a healthy day, the alarm goes off 4% of the time.
#
# Imagine 10,000 pump-days and fill in the boxes:
#
# | | alarm | no alarm | total |
# |---|---|---|---|
# | fault | ? | ? | ? |
# | healthy | ? | ? | ? |
# | total | ? | ? | 10,000 |
#
# Then: of all the pump-days **with an alarm**, what share had a fault? That share is the probability of a
# fault given an alarm, written P(fault | alarm).
#
# ✏️ **Exercise** · Keys `faults`, `true_alarms`, `false_alarms`, `all_alarms`, `p_fault_given_alarm` (three
# decimals).

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"faults": 100, "true_alarms": 95, "false_alarms": 396, "all_alarms": 491, "p_fault_given_alarm": 0.193}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
rates = U.js("alarm_rates.json")
DET, FA, PRIOR = rates["detection_rate"], rates["false_alarm_rate"], rates["fault_rate"]
print("stated rates:", {"detection": DET, "false alarm": FA, "fault": PRIOR})

# %% [markdown]
# ## 2 · Bayes rule as a function (3')
#
# Your count, written with rates in place of numbers, is **Bayes rule**:
#
# ```
#                         detection × fault rate
# P(fault | alarm) = ----------------------------------------------------
#                    detection × fault rate + false alarm × (1 - fault rate)
# ```
#
# The top is the share of pump-days with a fault *and* an alarm. The bottom is the share with an alarm at all.
#
# ✏️ **Exercise** · Write `bayes(detection, false_alarm, fault_rate)`.

# %%
def bayes(detection, false_alarm, fault_rate):
    # BEGIN SOLUTION
    hit = detection * fault_rate
    return hit / (hit + false_alarm * (1 - fault_rate))
    # END SOLUTION


# %%
try:
    p_exact = float(bayes(DET, FA, PRIOR))
except NotImplementedError:
    p_exact = U.reference("d4_1", "p_exact")
U.keep("d4_1", "p_exact", p_exact)
n = 10_000
U.hand_check(hand, {"faults": n * PRIOR, "true_alarms": n * PRIOR * DET, "false_alarms": n * (1 - PRIOR) * FA,
                    "all_alarms": n * PRIOR * DET + n * (1 - PRIOR) * FA, "p_fault_given_alarm": p_exact}, tol=0.001)
print(f"P(fault | alarm) = {p_exact:.4f}")

# %% [markdown]
# **Look at.** An alarm that catches 95% of faults is right about **one time in five**. Faults are rare: of
# 10,000 pump-days, 9,900 are healthy, and 4% of 9,900 is 396 false alarms, four times the 95 real ones. The
# rarity of the fault, its **base rate**, matters as much as the quality of the alarm.

# %% [markdown]
# ## 3 · A seeded simulation, with its standard error (7')
#
# Let the computer live through many pump-days. A **seed** makes the random numbers the same on every run, so
# your result can be reproduced.
#
# ✏️ **Exercise** · Write `simulate(n, rng)`. Draw `fault = rng.random(n) < PRIOR` (True on about 1% of
# days). Draw the alarm: on fault days it goes off when `rng.random(n) < DET`, on healthy days when
# `rng.random(n) < FA` (`np.where(fault, ..., ...)` chooses between the two). Return two counts: the number
# of alarms, and the number of alarms on fault days.

# %%
def simulate(n, rng):
    # BEGIN SOLUTION
    fault = rng.random(n) < PRIOR
    alarm = np.where(fault, rng.random(n) < DET, rng.random(n) < FA)
    return int(alarm.sum()), int((alarm & fault).sum())
    # END SOLUTION


# %%
N_SIM = U.pick(1_000_000, 200_000)
rng = np.random.default_rng(U.SEED)
try:
    alarms, true_alarms = simulate(N_SIM, rng)
except NotImplementedError:
    alarms, true_alarms = U.reference("d4_1", "sim")
U.keep("d4_1", "sim", [alarms, true_alarms])
p_sim = true_alarms / alarms
se = np.sqrt(p_sim * (1 - p_sim) / alarms)      # the standard error of a share estimated from `alarms` cases
print(f"{N_SIM:,} simulated pump-days: {alarms:,} alarms, {true_alarms:,} of them with a fault")
print(f"simulation: {p_sim:.4f} ± {se:.4f}   |   Bayes rule: {p_exact:.4f}   |   apart by {abs(p_sim - p_exact) / se:.1f} standard errors")
U.check(abs(p_sim - p_exact) < 3 * se, "hand calculation and simulation agree within the simulation's error")

# %% [markdown]
# **Look at.** The simulation does not give 0.1935 exactly, and it should not: it is an estimate from a
# finite number of alarms. Its **standard error** says how far such an estimate typically lands from the
# truth. Being within two or three standard errors is agreement. Session 3 today is about that error.

# %% [markdown]
# ## 4 · Hand, simulation and the plant's own log (4')

# %%
fault_log, alarm_log = U.alarm_log()
log_alarms = int(alarm_log.sum())
log_true = int((alarm_log & fault_log).sum())
p_log = log_true / log_alarms
se_log = np.sqrt(p_log * (1 - p_log) / log_alarms)
U.keep("d4_1", "log", [log_alarms, log_true])
U.table(["source", "alarms", "with a fault", "P(fault | alarm)", "standard error"],
        [["Bayes rule", "", "", p_exact, 0.0], ["simulation", alarms, true_alarms, p_sim, se],
         ["plant log, one year", log_alarms, log_true, p_log, se_log]], fmt="{:.4f}")
U.check(abs(p_log - p_exact) < 3 * se_log, "the year of real alarms is consistent with the stated rates")
print(f"In the plant's year, maintenance was called out {log_alarms} times and found a fault {log_true} times.")

# %% [markdown]
# ## 5 · Two sentences for the plant manager (4')
#
# The plant manager does not need the formula. She needs to know what the alarm can and cannot support.
#
# ✏️ **Exercise** · Return two sentences, as one string: what an alarm means, and what it must not be used
# for. Use numbers a manager can repeat. Then read them to your neighbour.

# %%
def my_two_sentences():
    # BEGIN SOLUTION
    return ("When this alarm goes off there is a real fault about one time in five, because faults are rare and "
            "4% of healthy pump-days raise it too. Use an alarm as a reason to inspect a pump, never as proof "
            "of a fault or as grounds to stop it without a check; a pump with no alarm is very likely healthy.")
    # END SOLUTION


# %%
try:
    sentences = my_two_sentences()
except NotImplementedError:
    sentences = None
p_fault_no_alarm = (1 - DET) * PRIOR / ((1 - DET) * PRIOR + (1 - FA) * (1 - PRIOR))
print(f"for reference: P(fault | no alarm) = {p_fault_no_alarm:.5f}, about 1 in {1 / p_fault_no_alarm:,.0f}")
if sentences is None:
    print("✏️ Two sentences not written yet.")
    if U.STRICT:
        raise AssertionError("the solution run has no sentences")
else:
    print(sentences)
    U.check(len(sentences.split()) >= 20, "two full sentences")

# %% [markdown]
# ## ✱ Stretch · When would the alarm be right half the time?
#
# Keep the detection rate and the fault rate. Find the false-alarm rate at which P(fault | alarm) = 0.5: set
# the two parts of the bottom of Bayes rule equal and solve, then confirm with your function.

# %%
def stretch():
    # BEGIN SOLUTION
    fa_half = DET * PRIOR / (1 - PRIOR)
    print(f"false-alarm rate {fa_half:.4f} gives P(fault | alarm) = {bayes(DET, fa_half, PRIOR):.3f}")
    # Under 1%: the false alarms must be as rare as the real ones. A fourfold improvement of the sensor.
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. "The alarm is 95% accurate, so an alarm means a 95% chance of a fault." What is wrong?
#    <details><summary>Answer</summary>95% is P(alarm | fault). The question asks P(fault | alarm), which also depends on how rare faults are and how often healthy pumps raise the alarm: 19%.</details>
# 2. The fault rate doubles to 2% in summer. Does an alarm mean more or less then?
#    <details><summary>Answer</summary>More: about 33%. The same alarm is more trustworthy where faults are more common.</details>
# 3. Why does the simulation not return exactly 0.1935?
#    <details><summary>Answer</summary>It is an estimate from a finite number of random pump-days. Its standard error says how far from the truth it typically lands.</details>
#
# ## Carry forward
#
# The capstone asks for this estimate, with its error, for the alarm of a second plant.
