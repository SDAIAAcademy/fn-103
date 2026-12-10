# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "jax>=0.4.30"]
# ///
# %% [markdown]
# # Lab 3.2 · One backward pass by hand
#
# Day 3 · Session 2 (The chain rule on a graph) · 25 min.
#
# A model's loss is a chain of small steps: square, multiply, add, subtract, square. The chain rule turns the slope of each step into the slope of the whole. You do it once by hand on a drawn graph, check it with finite differences, complete a small program that does the same bookkeeping, and then ask a library for the answer.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** One day of the two-parameter energy model, with numbers given in the lab. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: draw the graph, forward values, then every partial derivative (9')
# - [ ] 2 · Check the two gradients with finite differences (4')
# - [ ] 3 · Complete a small tape: the backward rule of two operations (7')
# - [ ] 4 · The same gradient from an automatic differentiation library (5')
# - [ ] ✱ Stretch · Add a second day to the loss and trace how the gradients add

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
# ## 1 · By hand: the graph, forward, then backward (9')
#
# One day: flow q = 3, measured energy E = 20. The model has two parameters, a = 2 and b = 1.5.
#
# ```
# u = q²          the square of the flow
# v = b × u       the part of the energy that grows with flow
# p = a + v       the predicted energy
# r = p - E       the residual
# L = r²          the loss
# ```
#
# **Draw it**: one box per line, an arrow from each input to the box that uses it. `a`, `b`, `q` and `E` are
# the leaves.
#
# **Forward**: compute u, v, p, r, L from top to bottom.
#
# **Backward**: start at the end with dL/dL = 1 and walk the arrows backwards. At each box multiply by the
# local slope of that step:
#
# | Step | Local slopes |
# |---|---|
# | L = r² | dL/dr = 2r |
# | r = p - E | dr/dp = 1 |
# | p = a + v | dp/da = 1, dp/dv = 1 |
# | v = b × u | dv/db = u, dv/du = b |
#
# So dL/dp = dL/dr × 1, then dL/da = dL/dp × 1 and dL/dv = dL/dp × 1, then dL/db = dL/dv × u. Write each
# value next to its arrow on your drawing. **Keep the drawing**: it is the evidence of the third outcome.
#
# ✏️ **Exercise** · Keys `u`, `v`, `p`, `r`, `L`, `dL_dr`, `dL_dp`, `dL_da`, `dL_db`.

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"u": 9, "v": 13.5, "p": 15.5, "r": -4.5, "L": 20.25,
            "dL_dr": -9, "dL_dp": -9, "dL_da": -9, "dL_db": -81}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None

# %% [markdown]
# ## 2 · Check the two gradients with finite differences (4')
#
# ✏️ **Exercise** · Write `fd_gradient(a, b, h)`: the central differences of `loss_one_day` with respect to
# `a` and to `b` (lab 3.1). Return the pair `(dL_da, dL_db)`.

# %%
Q_DAY, E_DAY = 3.0, 20.0


def loss_one_day(a, b):
    return (a + b * Q_DAY ** 2 - E_DAY) ** 2


def fd_gradient(a, b, h=1e-5):
    # BEGIN SOLUTION
    dL_da = (loss_one_day(a + h, b) - loss_one_day(a - h, b)) / (2 * h)
    dL_db = (loss_one_day(a, b + h) - loss_one_day(a, b - h)) / (2 * h)
    return dL_da, dL_db
    # END SOLUTION


# %%
try:
    fd = [float(g) for g in fd_gradient(2.0, 1.5)]
except NotImplementedError:
    fd = U.reference("d3_2", "fd")
U.keep("d3_2", "fd", fd)
u = Q_DAY ** 2
v = 1.5 * u
p = 2.0 + v
r = p - E_DAY
print("finite differences: dL/da = %.4f, dL/db = %.4f" % tuple(fd))
U.hand_check(hand, {"u": u, "v": v, "p": p, "r": r, "L": r ** 2, "dL_dr": 2 * r, "dL_dp": 2 * r,
                    "dL_da": fd[0], "dL_db": fd[1]}, tol=0.001)

# %% [markdown]
# **Look at.** dL/db is nine times dL/da, because b is multiplied by u = 9 before it reaches the loss: a
# nudge to b is nine times as loud. Both are negative: the model predicts too little (r is negative), so
# raising either parameter lowers the loss.

# %% [markdown]
# ## 3 · Complete a small tape (7')
#
# What you did by hand is mechanical, so a program can do it. Each `Var` below remembers its value and, for
# each input it was computed from, the **local slope**. `backward()` walks from the end to the leaves and
# multiplies, exactly like your arrows. Addition and subtraction are written. Two rules are missing.
#
# ✏️ **Exercise** · Complete `__mul__` and `square`. Each returns a new `Var` with its value and a list of
# `(input, local slope)` pairs. For a product x × y the local slope with respect to x is y's value, and the
# other way round. For x² it is 2x.

# %%
class Var:
    def __init__(self, value, inputs=()):
        self.value = float(value)
        self.inputs = list(inputs)      # pairs (input Var, local slope)
        self.grad = 0.0

    def __add__(self, other):
        return Var(self.value + other.value, [(self, 1.0), (other, 1.0)])

    def __sub__(self, other):
        return Var(self.value - other.value, [(self, 1.0), (other, -1.0)])

    def __mul__(self, other):
        # BEGIN SOLUTION
        return Var(self.value * other.value, [(self, other.value), (other, self.value)])
        # END SOLUTION

    def square(self):
        # BEGIN SOLUTION
        return Var(self.value ** 2, [(self, 2 * self.value)])
        # END SOLUTION

    def backward(self):
        order, seen = [], set()

        def visit(node):                 # list every node after the nodes it depends on
            if id(node) not in seen:
                seen.add(id(node))
                for parent, _ in node.inputs:
                    visit(parent)
                order.append(node)

        visit(self)
        self.grad = 1.0                  # dL/dL = 1
        for node in reversed(order):     # from the loss back to the leaves
            for parent, slope in node.inputs:
                parent.grad += node.grad * slope      # the chain rule


# %%
try:
    a, b, q, Em = Var(2.0), Var(1.5), Var(Q_DAY), Var(E_DAY)
    L = (a + b * q.square() - Em).square()
    L.backward()
    tape = [L.value, a.grad, b.grad, q.grad]
except NotImplementedError:
    tape = U.reference("d3_2", "tape")
U.keep("d3_2", "tape", tape)
print("tape: L = %.2f, dL/da = %.1f, dL/db = %.1f, dL/dq = %.1f" % tuple(tape))
U.check(abs(tape[0] - 20.25) < 1e-12 and abs(tape[1] + 9) < 1e-12 and abs(tape[2] + 81) < 1e-12,
        "the tape gives L = 20.25, dL/da = -9 and dL/db = -81: your hand values")
U.check(abs(tape[3] + 81) < 1e-12, "it also gives dL/dq = -81, the slope with respect to the flow, at no extra cost")

# %% [markdown]
# **Look at.** One backward walk gave the slope of the loss with respect to *every* leaf, the flow included.
# Finite differences need two evaluations of the loss per parameter; a model with a million parameters would
# need two million. The backward pass needs one. This is **automatic differentiation**, and its backward
# form is what the training of every neural network runs on, under the name backpropagation.

# %% [markdown]
# ## 4 · The same gradient from a library (5')
#
# JAX is one of several array libraries that record the graph for you (PyTorch is another).
# `jax.grad(f)` returns a new function that computes the gradient of `f` with respect to its first argument.
#
# ✏️ **Exercise** · Write `model_loss(w)` for a parameter array `w = [a, b]`: the same loss as before, written
# with `w[0]` and `w[1]`. Ordinary arithmetic is enough.

# %%
import jax
import jax.numpy as jnp


def model_loss(w):
    # BEGIN SOLUTION
    return (w[0] + w[1] * Q_DAY ** 2 - E_DAY) ** 2
    # END SOLUTION


# %%
try:
    auto = [float(g) for g in jax.grad(model_loss)(jnp.array([2.0, 1.5]))]
except NotImplementedError:
    auto = U.reference("d3_2", "auto")
U.keep("d3_2", "auto", auto)
U.table(["gradient", "by hand", "finite differences", "tape", "library"],
        [["dL/da", -9.0, fd[0], tape[1], auto[0]], ["dL/db", -81.0, fd[1], tape[2], auto[1]]], fmt="{:.4f}")
U.check(abs(auto[0] + 9) < 1e-3 and abs(auto[1] + 81) < 1e-3, "four routes, one gradient")

# %% [markdown]
# ## ✱ Stretch · A second day
#
# Add a second day (q = 4, E = 30) and define the loss as the **sum** of the two days' squared residuals.
# Compute the gradient with your tape. Check that it equals the sum of the two days' gradients, and say why.

# %%
def stretch():
    # BEGIN SOLUTION
    a, b = Var(2.0), Var(1.5)
    day1 = (a + b * Var(3.0).square() - Var(20.0)).square()
    day2 = (a + b * Var(4.0).square() - Var(30.0)).square()
    (day1 + day2).backward()
    print("dL/da =", a.grad, "| dL/db =", b.grad)
    # Day 2 alone: r = 2 + 24 - 30 = -4, so dL/da = -8 and dL/db = -8 * 16 = -128. Sums: -17 and -209.
    # a and b feed both days, and backward() adds what arrives along each arrow: slopes of a sum add.
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. In the graph, which value does the box `v = b × u` pass back to `b`?
#    <details><summary>Answer</summary>What arrived at v (dL/dv = -9) times the local slope dv/db = u = 9: -81.</details>
# 2. Why is the backward pass cheaper than finite differences for a model with many parameters?
#    <details><summary>Answer</summary>One backward walk yields the slope for every parameter. Finite differences need two loss evaluations per parameter.</details>
# 3. Your tape and the library disagree in the sixth digit. Is something wrong?
#    <details><summary>Answer</summary>No. The library computes with 32-bit floats by default, about seven digits. Compare with a tolerance.</details>
#
# ## Carry forward
#
# Lab 3.3 uses the gradient of this loss, averaged over 90 days, to walk downhill.
