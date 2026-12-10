# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9", "sympy>=1.13", "jax>=0.4.30"]
# ///
# %% [markdown]
# # Setup check
#
# Run this notebook once before Day 1. It imports every library the labs use, reads one file of the plant's
# log and prints what is missing. Nothing here calls or downloads a model, and no key is needed.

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

# %%
import importlib
import marjan as U  # also makes printing safe on a console that is not UTF-8

missing = []
for name in ["numpy", "matplotlib", "sympy", "jax"]:
    try:
        module = importlib.import_module(name)
        print(f"✅ {name} {module.__version__}")
    except ImportError:
        missing.append(name)
        print(f"❌ {name} is not installed")

# %%
import numpy as np

names, kinds, X = U.pumps()
print("✅ plant log found:", X.shape, "pumps by channels;", "mode:", U.MODE)
a = np.array([2, 2, 1])
print("✅ arrays work: (2, 2, 1) dotted with itself is", a @ a)

# %%
if missing:
    print("Missing:", ", ".join(missing), "-> locally run `uv sync` in labs/; in Colab rerun the first cell.")
else:
    print("Everything is in place. See you on Day 1: bring paper and a pen.")
assert not missing
