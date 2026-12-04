import json
from pathlib import Path

import numpy as np
import pytest
from tritonclient.utils import InferenceServerException

from common import DIM, TOP_K, encode

QUERIES = json.loads((Path(__file__).parent / "queries.json").read_text(encoding="utf-8"))


def test_known_objects_find_themselves(client, catalog, model):
    ids = [7, 1234, 9999, 20_000, 31_415, 45_678, 50_000, 66_666, 77_777, 88_888, 99_999]
    vectors = encode(model, catalog.loc[ids, "description"].tolist())
    for item_id, vector in zip(ids, vectors):
        found = client.search_vector(vector)
        assert len(found) == TOP_K
        assert all(isinstance(x, int) for x in found)
        assert found[0] == item_id


def test_service_matches_local_faiss(client, index, catalog, model):
    vector = encode(model, [catalog.loc[4242, "title"]])[0]
    _, local = index.search(vector.reshape(1, -1), TOP_K)
    assert client.search_vector(vector) == local[0].tolist()


@pytest.mark.parametrize("shape", [(DIM - 1,), (DIM + 1,), (2, DIM)])
def test_wrong_dim_rejected_then_ok(client, catalog, model, shape):
    with pytest.raises(InferenceServerException):
        client.search_vector(np.ones(shape, dtype=np.float32))
    vector = encode(model, [catalog.loc[7, "description"]])[0]
    assert client.search_vector(vector)[0] == 7


def test_hit_at_5_on_titles(client, model):
    # запрос — заголовок статьи, в индексе только описания; подходящий ID задан заранее
    vectors = encode(model, [q["query"] for q in QUERIES])
    hits = [q["relevant_id"] in client.search_vector(v) for q, v in zip(QUERIES, vectors)]
    hit5 = sum(hits) / len(hits)
    print(f"Hit@5 = {hit5:.2f} на {len(hits)} запросах")
    # на локальном FAISS получилось 0.58, сервис должен дать то же
    assert hit5 >= 0.5
