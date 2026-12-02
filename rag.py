import glob
import os

import chromadb
from chromadb.utils import embedding_functions

EMBED = embedding_functions.ONNXMiniLM_L6_V2()   # same all-MiniLM-L6-v2 model, no PyTorch
EMBED_NAME = "ONNXMiniLM_L6_V2"


def chunk_text(text, size=400, overlap=60):
    """Cut text into chunks of `size` characters starting every size-overlap characters.

    A start position is used only while start + overlap < len(text), so the last chunk
    is never made only of text the previous chunk already covered.
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policies(folder="data/policies"):
    """Read the policy files and return {file name: text}, sorted by file name."""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path) as f:
            out[os.path.basename(path)] = f.read()
    return out


def build_collection(size=400, overlap=60, name="policies"):
    """Chunk all policies, embed them and store them in an in-memory Chroma collection (cosine distance)."""
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, embedding_function=EMBED, metadata={"hnsw:space": "cosine"})
    ids, docs, metas, per_file = [], [], [], {}
    for fname, text in load_policies().items():
        chunks = chunk_text(text, size, overlap)
        per_file[fname] = len(chunks)
        for i, c in enumerate(chunks):
            ids.append(f"{fname}::{i}")
            docs.append(c)
            metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, per_file


def retrieve(col, query, k=3):
    """Return the top-k chunks as dicts with source, similarity (1 - cosine distance) and text."""
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


if __name__ == "__main__":
    col, per_file = build_collection()
    print("embedding function:", EMBED_NAME)
    print("chunks per file:", per_file, "| total:", sum(per_file.values()),
          " [13: cancellation 2, plan change 3, recharge 3, retention 3, technical 2]")
    print("collection size:", col.count())
    for hit in retrieve(col, "My top-up money was deducted but the recharge did not go through. When will I get it back?"):
        print(f"  {hit['source']}  similarity {hit['similarity']:.3f}")