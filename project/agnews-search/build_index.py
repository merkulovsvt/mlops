"""Отбирает статьи AG News, считает эмбеддинги описаний и строит индекс FAISS."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from common import (
    DATA_DIR,
    DATASET,
    DATASET_FILE,
    DATASET_REVISION,
    DIM,
    MODEL,
    MODEL_REVISION,
    encode,
    load_model,
)


def clean(text):
    return " ".join(str(text).split())


def select_articles(limit):
    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    df = pd.read_parquet(path)
    df["title"] = df["title"].map(clean)
    df["description"] = df["description"].map(clean)
    df = df[(df["title"].str.len() > 0) & (df["description"].str.len() >= 20)]

    # Оставляем только однозначные пары: заголовок и описание больше нигде не встречаются
    titles = df["title"].str.lower()
    descriptions = df["description"].str.lower()
    df = df[~titles.duplicated(keep=False) & ~descriptions.duplicated(keep=False)].copy()

    # Порядок по sha256 описания: выборка по всему датасету, но одна и та же при каждом запуске
    df["key"] = df["description"].map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    df = df.sort_values("key").head(limit).reset_index(drop=True)
    df.insert(0, "id", np.arange(len(df), dtype=np.int64))
    return df[["id", "title", "description"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    catalog = select_articles(args.limit)
    if len(catalog) < args.limit:
        raise SystemExit(f"only {len(catalog)} articles left after dedup")

    model = load_model()
    vectors = encode(model, catalog["description"].tolist(), progress=True)
    assert vectors.shape == (len(catalog), DIM)

    # Точный поиск по скалярному произведению; позиция вектора в индексе = id статьи
    index = faiss.IndexFlatIP(DIM)
    index.add(vectors)
    seconds = time.perf_counter() - start

    index_path = args.out / "index.faiss"
    faiss.write_index(index, str(index_path))
    catalog.to_parquet(args.out / "catalog.parquet", index=False)
    meta = {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "dim": DIM,
        "metric": "cosine (inner product of L2-normalized vectors)",
        "count": index.ntotal,
        "unique_ids": int(catalog["id"].nunique()),
        "build_seconds": round(seconds, 1),
        "index_bytes": index_path.stat().st_size,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"vectors: {index.ntotal}, dim: {index.d}, unique ids: {meta['unique_ids']}")
    print(f"build: {seconds:.1f} s, index: {meta['index_bytes'] / 2**20:.1f} MiB -> {args.out}")


if __name__ == "__main__":
    main()
