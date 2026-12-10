# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 2.4 · Ranking maintenance notes with supplied embeddings
#
# Day 2 · Session 4 (Language models use the same algebra) · 25 min.
#
# The maintenance lead keeps short maintenance notes, some in Arabic and some in English. A language model can turn each note into a vector of 384 numbers, an embedding, so that notes with a similar meaning point in a similar direction. The embeddings are supplied: this lab calls no model. You rank notes against a query with the cosine of Day 1, and you measure how much the language of a note moves its score.
#
# **AI policy.** Step 1 is by hand, on paper, with no assistant and no code (AI-off). From step 2 on, a tutor assistant may give hints, never the answer (AI-tutor).
#
# **Reference state.** `data/notes.json` (30 notes, 15 topics each written in English and in Arabic, and six queries) and `data/notes_embeddings.npz` (their embeddings, computed once by the trainer's tool with an open multilingual model). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · By hand: rank three notes against a query in two dimensions (5')
# - [ ] 2 · Load the embeddings: shapes and norms (3')
# - [ ] 3 · Rank all notes for one query with one product (6')
# - [ ] 4 · Six queries: is the right note in the top three (5')
# - [ ] 5 · The language gap: a note against its own translation (6')
# - [ ] ✱ Stretch · Project the 30 notes on two principal components and colour by language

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
# ## 1 · By hand: rank three notes in two dimensions (5')
#
# A query q = (1, 0) and three notes: n1 = (3, 4), n2 = (4, 3), n3 = (0, 2).
#
# Compute the cosine of q with each note, and say which note ranks first.
#
# ✏️ **Exercise** · Keys `cos_1`, `cos_2`, `cos_3`, and `top` (one of `"n1"`, `"n2"`, `"n3"`).

# %%
def my_hand_answers():
    # BEGIN SOLUTION
    return {"cos_1": 0.6, "cos_2": 0.8, "cos_3": 0, "top": "n2"}
    # END SOLUTION


# %%
try:
    hand = my_hand_answers()
except NotImplementedError:
    hand = None
q = np.array([1.0, 0.0])
toy = np.array([[3.0, 4], [4, 3], [0, 2]])
toy_cos = (toy @ q) / (np.sqrt((toy * toy).sum(axis=1)) * np.sqrt(q @ q))
U.hand_check(hand, {"cos_1": toy_cos[0], "cos_2": toy_cos[1], "cos_3": toy_cos[2], "top": f"n{toy_cos.argmax() + 1}"})

# %% [markdown]
# ## 2 · Load the embeddings: shapes and norms (3')
#
# ✏️ **Exercise** · Write `unit_rows(M)`: divide every row of `M` by its norm, so that a dot product of two
# rows is their cosine (lab 1.1, step 4).

# %%
notes, queries, N, Q = U.notes()
print("notes:", N.shape, "| queries:", Q.shape)
print("a note:", notes[0]["id"], notes[0]["lang"], "|", notes[0]["text"])
print("its translation:", notes[1]["id"], notes[1]["lang"], "|", notes[1]["text"])
print("first five of its 384 numbers:", N[0, :5])
print("norms of the first five notes:", np.sqrt((N * N).sum(axis=1))[:5])


def unit_rows(M):
    # BEGIN SOLUTION
    return M / np.sqrt((M * M).sum(axis=1, keepdims=True))
    # END SOLUTION


# %%
try:
    Nn, Qn = unit_rows(N), unit_rows(Q)
except NotImplementedError:
    Nn, Qn = U.reference("d2_4", "Nn"), U.reference("d2_4", "Qn")
U.keep("d2_4", "Nn", np.round(Nn, 6)), U.keep("d2_4", "Qn", np.round(Qn, 6))
U.check(np.allclose((Nn * Nn).sum(axis=1), 1, atol=1e-4), "every note now has norm 1")

# %% [markdown]
# ## 3 · Rank all notes for one query, with one product (6')
#
# Query Q2 is "membrane cleaning". Its scores against all 30 notes are one product: (30, 384) @ (384,).
#
# ✏️ **Exercise** · Write `rank_notes(qvec, Nn)`: return `(scores, order)`, where `scores = Nn @ qvec` and
# `order` lists the note indices from the highest score to the lowest (`np.argsort(-scores)`).

# %%
def rank_notes(qvec, Nn):
    # BEGIN SOLUTION
    scores = Nn @ qvec
    return scores, np.argsort(-scores)
    # END SOLUTION


# %%
try:
    scores, order = rank_notes(Qn[1], Nn)
except NotImplementedError:
    scores, order = U.reference("d2_4", "scores"), U.reference("d2_4", "order").astype(int)
U.keep("d2_4", "scores", np.round(scores, 6)), U.keep("d2_4", "order", order)
print("query:", queries[1]["text"])
for i in order[:4]:
    print(f"  {scores[i]:.2f}  {notes[i]['id']} ({notes[i]['lang']}, {notes[i]['topic']})  {notes[i]['text'][:60]}")
U.check(scores.shape == (30,) and notes[order[0]]["topic"] == "membrane", "the top note is about membranes")
U.check(notes[order[0]]["lang"] == "en" and notes[order[1]]["topic"] == "membrane",
        "the English note ranks first, its Arabic translation second, with a lower score")

# %% [markdown]
# ## 4 · Six queries at once (5')
#
# All scores of all queries: (6, 384) @ (384, 30) gives (6, 30). Each query was written with one topic in
# mind. Is a note of that topic among its top three?

# %%
S = Qn @ Nn.T
print("S:", S.shape)
hits = 0
top_rows = []
for qi, query in enumerate(queries):
    top3 = np.argsort(-S[qi])[:3]
    found = any(notes[i]["topic"] == query["topic"] for i in top3)
    hits += found
    top_rows.append([query["id"], query["lang"], query["topic"],
                     ", ".join(f"{notes[i]['topic']}/{notes[i]['lang']} {S[qi, i]:.2f}" for i in top3), "yes" if found else "no"])
U.table(["query", "lang", "wanted", "top three (topic/language score)", "found"], top_rows)
U.keep("d2_4", "hits", hits)
first_right = sum(notes[int(np.argmax(S[qi]))]["topic"] == queries[qi]["topic"] for qi in range(6))
U.keep("d2_4", "first_right", first_right)
print(f"wanted topic in the top three: {hits} of 6; ranked first: {first_right} of 6")
U.check(hits >= 5, "retrieval by cosine finds the wanted topic for at least five of six queries")

# %% [markdown]
# **Look at.** Query Q4, "تسريب ماء من المضخة" (water leaking from the pump), puts a note about the
# conductivity of the product water first and the seal note second. Both notes are about water; the vectors
# are close. A ranking is a list of candidates, not an answer.

# %% [markdown]
# ## 5 · The language gap (6')
#
# Notes come in pairs: note 0 and note 1 say the same thing in English and in Arabic, and so on. If the
# vectors held meaning only, each pair would have cosine 1.
#
# ✏️ **Exercise** · Write `pair_cosines(Nn)`: the 15 cosines between each English note (rows 0, 2, 4, …:
# `Nn[0::2]`) and its Arabic translation (`Nn[1::2]`). Multiply entry by entry and sum along each row.

# %%
def pair_cosines(Nn):
    # BEGIN SOLUTION
    return (Nn[0::2] * Nn[1::2]).sum(axis=1)
    # END SOLUTION


# %%
try:
    pairs = pair_cosines(Nn)
except NotImplementedError:
    pairs = U.reference("d2_4", "pairs")
U.keep("d2_4", "pairs", np.round(pairs, 6))
G = Nn @ Nn.T
en, ar = np.arange(0, 30, 2), np.arange(1, 30, 2)
other_topic = ~np.eye(15, dtype=bool)
same_lang = np.concatenate([G[np.ix_(en, en)][other_topic], G[np.ix_(ar, ar)][other_topic]]).mean()
gap = {"translation_mean": float(pairs.mean()), "translation_min": float(pairs.min()),
       "translation_max": float(pairs.max()), "same_language_other_topic": float(same_lang)}
U.keep("d2_4", "gap", gap)
print({k: round(v, 2) for k, v in gap.items()})
weakest = int(pairs.argmin())
print("weakest pair:", notes[2 * weakest]["topic"], "|", notes[2 * weakest]["text"])
U.check(pairs.shape == (15,) and pairs.max() < 0.95, "no translation pair reaches cosine 1")
U.check(pairs.mean() > same_lang + 0.2, "a note is still closer to its translation than to other notes in its own language")

# %% [markdown]
# **Look at.** The same sentence in two languages has a cosine of about 0.7, not 1, and for one pair below
# 0.5. In step 3 the English note outranked its own Arabic translation by a wide margin for an English query.
# The vectors carry meaning *and* the habits of the text the model was trained on: which language, which
# wording, which topics it saw often. A search built on them will favour some notes for reasons that have
# nothing to do with what the notes say. Measure it, as here, before relying on it.

# %% [markdown]
# ## ✱ Stretch · Two principal components of the 30 notes
#
# Centre `Nn`, find its first two principal directions (lab 2.3; with 384 columns use
# `np.linalg.svd(centred, full_matrices=False)` and take the first two rows of `Vt`), project, and plot the
# notes coloured by language. Do the languages separate?

# %%
def stretch():
    # BEGIN SOLUTION
    centred = Nn - Nn.mean(axis=0)
    _, s, Vt = np.linalg.svd(centred, full_matrices=False)
    T = centred @ Vt[:2].T
    plt = U.plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(T[en, 0], T[en, 1], label="English")
    ax.scatter(T[ar, 0], T[ar, 1], label="Arabic")
    ax.legend()
    plt.show()
    print("share of the first two components:", np.round((s ** 2 / (s ** 2).sum())[:2], 3))
    print("mean of component 1, English and Arabic:", round(float(T[en, 0].mean()), 3), round(float(T[ar, 0].mean()), 3))
    # END SOLUTION


try:
    stretch()
except NotImplementedError:
    print("✱ stretch not done")

# %% [markdown]
# ## Checkpoint
#
# 1. `Qn` is (6, 384) and `Nn` is (30, 384). What is `Qn @ Nn.T`, in words?
#    <details><summary>Answer</summary>A (6, 30) table: the cosine of every query with every note.</details>
# 2. What in this lab needed a language model, and what did not?
#    <details><summary>Answer</summary>Making the vectors needed a model, once. Ranking is a matrix product and a sort: the algebra of Day 1.</details>
# 3. A translation pair has cosine 0.45. What does that tell you about a search over these notes?
#    <details><summary>Answer</summary>That it can miss a relevant note because of its language or wording. Embeddings inherit the habits and the biases of their training text.</details>
#
# ## Carry forward
#
# FN-105 explains where embeddings come from. The AI Engineering track builds retrieval systems on them and
# evaluates them; this lab is the algebra they rest on.
