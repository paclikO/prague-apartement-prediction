"""Extract and cache frozen pretrained Czech/Multilingual Transformer embeddings
using intfloat/multilingual-e5-small (384-dim, L2-normalized) for labeled_df (5,000 rows).

Zero target usage -> strictly zero leakage. Submission data remains untouched until final inference.
"""
import time
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

from data import load_labeled_data

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
OUT_PATH = CACHE_DIR / "text_emb_e5_small_labeled.npz"
MODEL_NAME = "intfloat/multilingual-e5-small"


def main():
    t0 = time.time()
    df = load_labeled_data()
    texts = [
        f"passage: {a}. {t}"
        for a, t in zip(df["address"].fillna("").astype(str), df["text"].fillna("").astype(str))
    ]
    print(f"Loading {MODEL_NAME} on CPU...", flush=True)
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = 256

    print(f"Encoding {len(texts)} Czech apartment descriptions (max_seq_length=256)...", flush=True)
    emb = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    np.savez(OUT_PATH, ids=df["id"].values, embeddings=emb)
    print(f"Saved {emb.shape} embeddings to {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
