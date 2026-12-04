from pathlib import Path

import numpy as np

DATASET = "sentence-transformers/agnews"
DATASET_REVISION = "e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d"
DATASET_FILE = "pair/train-00000-of-00001.parquet"

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIM = 384

TRITON_MODEL = "agnews_search"
TOP_K = 5
DATA_DIR = Path(__file__).parent / "data"


def load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu")


def encode(model, texts, progress=False):
    # единичная длина: скалярное произведение = косинусная близость
    vectors = model.encode(
        texts,
        batch_size=256,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=progress,
    )
    return vectors.astype(np.float32)


def load_catalog(data_dir=DATA_DIR):
    import pandas as pd

    return pd.read_parquet(Path(data_dir) / "catalog.parquet").set_index("id", drop=False)
