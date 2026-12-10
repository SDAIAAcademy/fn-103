# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Pre-work · Algebra and functions refresher
#
# Guided self-study before Day 1, about two hours. The course assumes that you can solve a linear equation
# and read a function graph. This notebook reminds you of the eight things the four days lean on, each with
# a worked example, and ends in an **entry quiz** of eight questions that checks itself.
#
# Work with paper beside the keyboard, and without an assistant: the quiz tells you, and your trainer, where
# to slow down on Day 1. Nothing here is graded.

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

# %% [markdown]
# ## 1 · A linear equation
#
# Solve 3x + 4 = 19. Subtract 4 from both sides: 3x = 15. Divide both sides by 3: x = 5. Whatever you do to
# one side, do to the other.
#
# ## 2 · Two equations, two unknowns
#
# x + y = 10 and x - y = 2. Add the equations: 2x = 12, so x = 6; then y = 4. Adding or subtracting
# equations to remove one unknown is called elimination. Day 2 uses it.
#
# ## 3 · A function and its graph
#
# A function is a rule that gives one output for each input: f(x) = 2x + 1 gives f(3) = 7. Its graph is the
# set of points (x, f(x)).

# %%
plt = U.plt()
x = np.linspace(0, 6, 50)
fig, ax = plt.subplots()
ax.plot(x, 2 * x + 1, label="f(x) = 2x + 1")
ax.plot(x, 0.5 * x ** 2, label="g(x) = 0.5 x²")
ax.set(xlabel="x", ylabel="output")
ax.legend()
plt.show()

# %% [markdown]
# ## 4 · The slope of a line
#
# The slope is the rise divided by the run between any two points of the line. Through (1, 3) and (4, 9):
# (9 - 3) / (4 - 1) = 2. In y = m x + c the slope is m and c is where the line crosses the vertical axis.
# The curve g above has no single slope: it gets steeper. Day 3 is about that.
#
# ## 5 · Powers and square roots
#
# 3² = 9, 2³ = 8, √16 = 4. A square root undoes a square. For a right-angled triangle with short sides 3
# and 4 the long side is √(3² + 4²) = 5 (Pythagoras). Day 1 uses it for the length of a vector.
#
# ## 6 · The sum sign
#
# Σ means "add them all up". For the numbers 2, 5, 3: Σx = 10 and Σx² = 4 + 25 + 9 = 38. The mean is the
# sum divided by how many there are: 10 / 3.
#
# ## 7 · Percentages and shares
#
# 4% of 9,900 is 0.04 × 9,900 = 396. "95 of 491" as a share is 95 / 491 = 0.193, or 19.3%. Day 4 runs on
# this.
#
# ## 8 · Brackets and order
#
# 2 × (3 + 4)² = 2 × 49 = 98: brackets first, then powers, then multiplication. And (a + b)² is
# a² + 2ab + b², not a² + b².

# %% [markdown]
# ## Entry quiz
#
# Eight questions, on paper first. Then return your answers from `my_quiz_answers` and run the check.
#
# 1. Solve 5x - 3 = 22. (`q1`)
# 2. x + y = 9 and x - y = 1. What is x? (`q2`)
# 3. f(x) = 3x - 2. What is f(4)? (`q3`)
# 4. A line passes through (2, 5) and (6, 13). What is its slope? (`q4`)
# 5. What is √(6² + 8²)? (`q5`)
# 6. For the numbers 1, 2, 3, 4: what is Σx²? (`q6`)
# 7. What is 5% of 9,800? (`q7`)
# 8. From the graph above: at which x do f and g cross, to the nearest whole number? (`q8`)

# %%
def my_quiz_answers():
    # BEGIN SOLUTION
    return {"q1": 5, "q2": 5, "q3": 10, "q4": 2, "q5": 10, "q6": 30, "q7": 490, "q8": 4}
    # END SOLUTION


# %%
try:
    answers = my_quiz_answers()
except NotImplementedError:
    answers = None
key = {"q1": 5, "q2": 5, "q3": 10, "q4": 2, "q5": 10, "q6": 30, "q7": 490, "q8": 4}
U.hand_check(answers, key, tol=0.5)

# %% [markdown]
# **Reading your result.** Seven or eight ticks: you are ready. Five or six: reread the sections of the
# questions you missed and try them again. Fewer: tell your trainer before Day 1; the first sessions leave
# room for it, and the tutor assistant (see `tutor_instruction.md`) can walk you through this page with
# hints.
