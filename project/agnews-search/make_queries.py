"""Новые запросы для Hit@5: заголовки статей (в индексе их нет, только описания)."""

import json
from pathlib import Path

import numpy as np

from common import load_catalog

catalog = load_catalog()
ids = sorted(np.random.default_rng(2026).choice(len(catalog), 50, replace=False).tolist())
queries = [{"relevant_id": i, "query": catalog.loc[i, "title"]} for i in ids]
out = Path(__file__).parent / "tests" / "queries.json"
out.write_text(json.dumps(queries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"{len(queries)} queries -> {out}")
