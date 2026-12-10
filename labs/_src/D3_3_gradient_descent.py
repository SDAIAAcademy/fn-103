# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 3.3 · Three learning rates, three loss curves
#
# Day 3 · Session 3 (Gradient descent) · 25 min.
#
# The gradient points uphill. Step the other way, again and again, and the loss falls: that is how a model is fitted when no formula gives the answer. You take six steps by hand, then fit the plant's energy curve with three learning rates and read what each loss curve says.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/daily.csv`: 90 days of flow and energy. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: two steps at each of three step sizes (6')
# - [ ] 2 · The loss and its gradient for the energy curve (5')
# - [ ] 3 · The descent loop (5')
# - [ ] 4 · Three learning rates: plot and read each loss curve (6')
# - [ ] 5 · Compare with the least-squares answer (3')
# - [ ] ✱ Stretch · Skip the scaling of the input and find a learning rate that still works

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
# ## 1 · By hand: two steps at each of three step sizes (6')
#
# A loss with one parameter: L(w) = (w - 3)². Its slope is L'(w) = 2 (w - 3), and its lowest point is w = 3.
#
# One step of gradient descent: **w ← w - step × L'(w)**. Start at w = 0 each time.
#
# 1. Step size 0.1: compute w after one step and after two.
# 2. Step size 0.5: the same.
# 3. Step size 1.1: the same.
#
# ✏️ **Exercise** · Keys `w1_small`, `w2_small` (step 0.1), `w1_half`, `w2_half` (0.5), `w1_big`, `w2_big` (1.1).

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"w1_small": 0.6, "w2_small": 1.08, "w1_half": 3, "w2_half": 3, "w1_big": 6.6, "w2_big": -1.32}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None


def two_steps(step):
    w, out = 0.0, []
    for _ in range(2):
        w = w - step * 2 * (w - 3)
        out.append(w)
    return out


U.hand_check(hand, {"w1_small": two_steps(0.1)[0], "w2_small": two_steps(0.1)[1], "w1_half": two_steps(0.5)[0],
                    "w2_half": two_steps(0.5)[1], "w1_big": two_steps(1.1)[0], "w2_big": two_steps(1.1)[1]}, tol=0.005)

# %% [markdown]
# **Look at.** Each step multiplies the distance to 3 by (1 - 2 × step). With 0.1 that factor is 0.8: steady
# progress. With 0.5 it is 0: there in one step. With 1.1 it is -1.2: each step jumps over the minimum and
# lands **farther** away on the other side.

# %% [markdown]
# ## 2 · The loss and its gradient for the energy curve (5')
#
# The model: energy ≈ w0 + w1 × z, where z is the squared flow, **scaled** to mean 0 and spread 1 (the
# stretch shows why). The loss is the mean squared residual over the 90 days. Its two partial derivatives,
# from lab 3.2 with a mean over the days:
#
# ```
# dL/dw0 = 2 × mean(r)        dL/dw1 = 2 × mean(r × z)        r = w0 + w1 × z - y
# ```
#
# ✏️ **Exercise** · Write `loss(w, z, y)` and `gradient(w, z, y)`; the gradient is an array of two numbers.

# %%
d = U.daily()
q, y = d["flow"], d["energy"]
z_mean, z_std = (q ** 2).mean(), (q ** 2).std()
z = (q ** 2 - z_mean) / z_std


def loss(w, z, y):
    # BEGIN SOLUTION
    r = w[0] + w[1] * z - y
    return (r ** 2).mean()
    # END SOLUTION


def gradient(w, z, y):
    # BEGIN SOLUTION
    r = w[0] + w[1] * z - y
    return np.array([2 * r.mean(), 2 * (r * z).mean()])
    # END SOLUTION


# %%
w_start = np.zeros(2)
try:
    L0, g0 = float(loss(w_start, z, y)), np.asarray(gradient(w_start, z, y), dtype=float)
except NotImplementedError:
    L0, g0 = U.reference("d3_3", "L0"), U.reference("d3_3", "g0")
U.keep("d3_3", "L0", L0), U.keep("d3_3", "g0", g0)
h = 1e-6
ref_loss = lambda w: ((w[0] + w[1] * z - y) ** 2).mean()
fd = np.array([(ref_loss(w_start + h * e) - ref_loss(w_start - h * e)) / (2 * h) for e in np.eye(2)])
print(f"loss at w = (0, 0): {L0:.1f} | gradient: {g0} | by central differences: {fd}")
U.check(np.allclose(g0, fd, rtol=1e-5), "the gradient matches a finite-difference check")

# %% [markdown]
# ## 3 · The descent loop (5')
#
# ✏️ **Exercise** · Write `descend(rate, steps, z, y)`. Start from `w = np.zeros(2)`. At each step, first
# append the current loss to a list, then update `w ← w - rate × gradient`. Return `(w, losses)`.

# %%
def descend(rate, steps, z, y):
    w = np.zeros(2)
    losses = []
    # BEGIN SOLUTION
    for _ in range(steps):
        losses.append(loss(w, z, y))
        w = w - rate * gradient(w, z, y)
    # END SOLUTION
    return w, losses


# %% [markdown]
# ## 4 · Three learning rates: plot and read each loss curve (6')
#
# The step size is called the **learning rate**. Run 60 steps with each of 0.005, 0.3 and 1.05.

# %%
RATES, STEPS = [0.005, 0.3, 1.05], 60
runs = {}
for rate in RATES:
    try:
        w, losses = descend(rate, STEPS, z, y)
        if len(losses) != STEPS:
            raise NotImplementedError
    except NotImplementedError:
        w, losses = U.reference("d3_3", f"w_{rate}"), U.reference("d3_3", f"losses_{rate}")
    U.keep("d3_3", f"w_{rate}", np.asarray(w)), U.keep("d3_3", f"losses_{rate}", [float(v) for v in losses])
    runs[rate] = (np.asarray(w), list(losses))

plt = U.plt()
fig, ax = plt.subplots()
for rate, (w, losses) in runs.items():
    ax.plot(losses, label=f"learning rate {rate}")
ax.set(yscale="log", xlabel="step", ylabel="loss (log scale)", title="Three learning rates")
ax.legend()
plt.show()
U.table(["learning rate", "loss at step 0", "step 10", "step 59"],
        [[rate, losses[0], losses[10], losses[-1]] for rate, (w, losses) in runs.items()], fmt="{:.4g}")

# %% [markdown]
# ✏️ **Exercise** · Read the three curves. Return a dictionary that gives each learning rate one of the
# words `"too small"`, `"good"`, `"too large"`. Then say each reading aloud to your neighbour in one
# sentence: what in the curve tells you?

# %%
def my_readings():
    # BEGIN SOLUTION
    return {"0.005": "too small", "0.3": "good", "1.05": "too large"}
    # END SOLUTION


# %%
try:
    readings = my_readings()
except NotImplementedError:
    readings = None
floor = min(runs[0.3][1])


def verdict(losses):
    if losses[-1] > losses[0]:
        return "too large"
    return "good" if losses[-1] < 1.01 * floor else "too small"


U.hand_check(readings, {str(rate): verdict(losses) for rate, (w, losses) in runs.items()})
U.check(runs[1.05][1][-1] > runs[1.05][1][0], "at 1.05 the loss ends higher than it started: each step overshoots")
U.check(runs[0.005][1][-1] > 10 * floor, "at 0.005 the loss is still falling after 60 steps: far from done")

# %% [markdown]
# **Look at.** Three shapes to recognise for the rest of your career. A curve that falls and flattens at a
# floor: done. A curve still sloping down when the steps run out: the rate is too small, or it needs more
# steps. A curve that rises or zigzags upward: the rate is too large. The floor is not zero: it is the noise
# the model cannot explain.

# %% [markdown]
# ## 5 · Compare with the least-squares answer (3')
#
# This model is linear in its parameters, so the normal equations of lab 2.1 give the exact answer. Descent
# should arrive at the same place.

# %%
X = np.column_stack([np.ones(len(z)), z])
w_exact = np.linalg.lstsq(X, y, rcond=None)[0]
w_gd = runs[0.3][0]
b_hat = w_gd[1] / z_std                    # back to the original units: energy ≈ a + b × q²
a_hat = w_gd[0] - w_gd[1] * z_mean / z_std
U.keep("d3_3", "ab", [a_hat, b_hat])
print("descent at 0.3:", w_gd, "| least squares:", w_exact)
print(f"in the plant's units: energy ≈ {a_hat:.2f} + {b_hat:.4f} × flow²   (the data were made with 14 and 0.35)")
print(f"loss floor {floor:.3f}: a typical miss of {np.sqrt(floor):.2f} MWh a day")
U.check(np.allclose(w_gd, w_exact, atol=1e-6), "gradient descent and least squares agree")

# %% [markdown]
# ## ✱ Stretch · Skip the scaling
#
# Fit energy ≈ a + b × q² directly, with the raw q² (values from 30 to 210) as the input. Try the learning
# rate 0.3, then find one that does not blow up. How many steps does it need to come near the answer?

# %%
def stretch():
    # BEGIN SOLUTION
    raw = q ** 2
    for rate, steps in [(0.3, 5), (1e-5, 2000), (5e-5, 200000)]:
        w = np.zeros(2)
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(steps):
                w = w - rate * gradient(w, raw, y)
        print(f"rate {rate:g}, {steps} steps: w = {w}, loss = {loss(w, raw, y):.4g}")
    # With raw inputs the loss is a long narrow valley: steep across (b), nearly flat along (a). The rate
    # must be tiny to survive the steep side, and then the flat side takes hundreds of thousands of steps.
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. A loss curve goes 800, 950, 1,300, 2,100. What do you change first?
#    <details><summary>Answer</summary>Lower the learning rate. A rising loss means each step overshoots the valley.</details>
# 2. After 60 steps the loss is still falling steadily. Two possible fixes?
#    <details><summary>Answer</summary>A larger learning rate, or more steps.</details>
# 3. Why does the loss not reach zero at the best parameters?
#    <details><summary>Answer</summary>The data are noisy: no curve of this form passes through all 90 points. The floor is the mean squared noise, here about 1.5.</details>
#
# ## Carry forward
#
# The capstone asks for this fit on a second plant, with three loss curves and a reading of each.
