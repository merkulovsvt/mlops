"""Клиент поиска: текст -> эмбеддинг на клиенте -> Triton -> 5 ID -> статьи из каталога."""

import argparse

import numpy as np
import tritonclient.http as httpclient

from common import TRITON_MODEL, encode, load_catalog, load_model


class SearchClient:
    def __init__(self, url="localhost:8000"):
        self.triton = httpclient.InferenceServerClient(url)

    def search_vector(self, vector):
        vector = np.asarray(vector, dtype=np.float32)
        tensor = httpclient.InferInput("EMBEDDING", list(vector.shape), "FP32")
        tensor.set_data_from_numpy(vector)
        output = httpclient.InferRequestedOutput("NEIGHBOR_IDS")
        result = self.triton.infer(TRITON_MODEL, [tensor], outputs=[output])
        return result.as_numpy("NEIGHBOR_IDS").tolist()


def main():
    parser = argparse.ArgumentParser()
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--text", help="произвольный запрос, например заголовок")
    query.add_argument("--id", type=int, help="взять описание статьи из каталога")
    parser.add_argument("--url", default="localhost:8000")
    args = parser.parse_args()

    catalog = load_catalog()
    text = args.text if args.text is not None else catalog.loc[args.id, "description"]
    vector = encode(load_model(), [text])[0]
    ids = SearchClient(args.url).search_vector(vector)

    print(f"query: {text}")
    print(f"NEIGHBOR_IDS: {ids}")
    for rank, item_id in enumerate(ids, 1):
        row = catalog.loc[item_id]
        print(f"{rank}. [{item_id}] {row['title']}\n   {row['description'][:160]}")


if __name__ == "__main__":
    main()
