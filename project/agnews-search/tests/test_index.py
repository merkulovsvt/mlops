import numpy as np

from build_index import select_articles
from common import DIM, encode


def test_selection_is_reproducible(catalog, meta):
    again = select_articles(meta["count"])
    assert again["id"].tolist() == catalog["id"].tolist()
    assert again["description"].tolist() == catalog["description"].tolist()


def test_index_matches_catalog(index, catalog, meta):
    assert index.ntotal == meta["count"] == len(catalog) == 100_000
    assert index.d == DIM
    assert catalog["id"].tolist() == list(range(len(catalog)))


def test_local_faiss_finds_itself(index, catalog, model):
    ids = list(range(0, 100_000, 10_000))
    vectors = encode(model, catalog.loc[ids, "description"].tolist())
    scores, found = index.search(vectors, 5)
    assert found[:, 0].tolist() == ids
    assert np.all(np.diff(scores, axis=1) <= 1e-6)
