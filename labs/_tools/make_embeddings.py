# /// script
# requires-python = ">=3.11"
# dependencies = ["fastembed>=0.4", "numpy>=2.0"]
# ///
"""The trainer's tool that writes data/notes_embeddings.npz for lab 2.4.

    uv run _tools/make_embeddings.py        (from labs/)

It downloads a small multilingual sentence-embedding model once (about 220 MB, run on the
processor through ONNX) and embeds the notes and queries of data/notes.json. Participants never
run this: the lab loads the file it wrote. Run it again only when notes.json changes or the
embedding model is replaced, then rerun the solution of lab 2.4 and update the slides that quote it.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DATA = Path(__file__).resolve().parents[1] / "data"

d = json.loads((DATA / "notes.json").read_text(encoding="utf-8"))
model = TextEmbedding(MODEL, cache_dir=str(Path(tempfile.gettempdir()) / "fn103-embedding-model"))
N = np.array(list(model.embed([n["text"] for n in d["notes"]])), dtype=np.float32)
Q = np.array(list(model.embed([q["text"] for q in d["queries"]])), dtype=np.float32)
np.savez_compressed(DATA / "notes_embeddings.npz", notes=N.round(5), queries=Q.round(5), model=np.array(MODEL))
print("wrote notes_embeddings.npz:", N.shape, Q.shape, "from", MODEL)
