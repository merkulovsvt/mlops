import json
import os

import faiss
import pytest
import tritonclient.http as httpclient

from common import DATA_DIR, TRITON_MODEL, load_catalog, load_model
from search_client import SearchClient

TRITON_URL = os.environ.get("TRITON_URL", "localhost:8000")


@pytest.fixture(scope="session")
def catalog():
    return load_catalog()


@pytest.fixture(scope="session")
def meta():
    return json.loads((DATA_DIR / "meta.json").read_text())


@pytest.fixture(scope="session")
def index():
    return faiss.read_index(str(DATA_DIR / "index.faiss"))


@pytest.fixture(scope="session")
def model():
    return load_model()


@pytest.fixture(scope="session")
def client():
    try:
        ready = httpclient.InferenceServerClient(TRITON_URL).is_model_ready(TRITON_MODEL)
    except Exception:
        ready = False
    if not ready:
        pytest.skip(f"Triton на {TRITON_URL} не отвечает")
    return SearchClient(TRITON_URL)
