# Поиск похожих новостей AG News: FAISS + Triton

Меркулов Святослав, М13-601. Ветка `project`.

По тексту новости сервис находит пять самых близких статей из каталога в 100 000 штук.
Эмбеддинг считает клиент, Triton получает вектор и возвращает пять ID статей.

## Данные и модель

- Датасет: [`sentence-transformers/agnews`](https://huggingface.co/datasets/sentence-transformers/agnews),
  ревизия `e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d`, файл `pair/train-00000-of-00001.parquet`.
- Отбор (`build_index.py`): лишние пробелы схлопываются, описания короче 20 символов выкидываются,
  убираются статьи, у которых заголовок или описание встречаются больше одного раза (без учёта регистра).
  Оставшиеся сортируются по sha256 описания, берутся первые 100 000 — ID это позиция в этом порядке (0…99 999).
  Порядок не зависит от случайности, поэтому при повторном запуске получаются те же статьи с теми же ID.
- Модель: [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
  ревизия `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Кодируется описание статьи
  (токенизатор модели, обрезка до 256 токенов, mean pooling), вектор нормируется до длины 1. Размерность 384.
- Индекс: `faiss.IndexFlatIP` — точный поиск по скалярному произведению, для единичных векторов это косинусная близость.
  Косинус выбран потому, что модель обучалась именно на нём: важно направление вектора, а не длина.
  Позиция вектора в индексе совпадает с ID статьи, текст по ID берётся из `data/catalog.parquet`.

## Версии

| | |
|---|---|
| Python (клиент, сборка индекса) | 3.12.13, зависимости зафиксированы в `pyproject.toml` и `uv.lock` |
| torch / sentence-transformers / transformers | 2.10.0 (CPU) / 6.3.0 / 5.25.0 |
| faiss-cpu | 1.16.0 (и в клиенте, и в Triton) |
| tritonclient | 2.75.0 |
| Triton | `nvcr.io/nvidia/tritonserver:26.11-py3` (Triton 2.75.0, Python 3.12.3, numpy 1.26.4),<br>digest `sha256:cdd351866b6dfbbae6abefee8bab47f2808cd0be33b6fb7825c6f591e5cb11e9` |

Проверял на Windows 11, Docker Desktop (Linux engine, x86_64), Git Bash, без GPU.
`nvcr.io` недоступен с российских IP (403) — образ Triton скачивал через VPN.

## Запуск

Все команды — из `project/agnews-search/`. Нужны [uv](https://docs.astral.sh/uv/) и Docker.

```bash
# окружение и индекс: data/index.faiss, data/catalog.parquet, data/meta.json
uv sync
uv run python build_index.py            # ~6 минут на CPU; --limit 1000 для быстрой пробы

# сервер: индекс монтируется только для чтения, читается один раз при старте модели
docker build -t agnews-triton server
docker run -d --name agnews-triton -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/data",target=/index,readonly agnews-triton
curl localhost:8000/v2/models/agnews_search/ready

# тесты и клиент
uv run pytest -v
uv run python search_client.py --id 31415
uv run python search_client.py --text "World leaders step up Mideast diplomacy"
```

В Git Bash на Windows перед `docker run` нужно `export MSYS_NO_PATHCONV=1`, а в `source=` — `$(pwd -W)/data`.
`tests/queries.json` уже лежит в репозитории; `make_queries.py` показывает, как он получен.

Сервис: модель `agnews_search` на Python backend (`server/model_repository/agnews_search`).
Вход `EMBEDDING` — FP32[384], выход `NEIGHBOR_IDS` — INT64[5] в порядке убывания близости.
Путь к индексу задан в `config.pbtxt` (`index_path`).

## Ресурсы при моём запуске

| | |
|---|---|
| Сборка индекса | 344 с (CPU) |
| `data/index.faiss` / `data/catalog.parquet` | 147 МБ / 18 МБ |
| Контейнер Triton после загрузки индекса | 205 МБ RAM |
| Образ `agnews-triton` | 26.9 ГБ на диске (9.8 ГБ скачивается) |
| `.venv` клиента | 1.1 ГБ |
| Кэш Hugging Face: модель / датасет | 88 МБ / 195 МБ |

После `docker restart agnews-triton` модель снова готова через ~3 секунды: индекс читается с диска, эмбеддинги не пересчитываются.

```text
I1204 21:47:30.049438 1 model_lifecycle.cc:478] "loading: agnews_search:1"
loaded /index/index.faiss: 100000 vectors, dim 384
I1204 21:47:32.861383 1 model_lifecycle.cc:854] "successfully loaded 'agnews_search'"
```

## Тесты

```text
$ uv run pytest -v
tests/test_index.py::test_selection_is_reproducible PASSED
tests/test_index.py::test_index_matches_catalog PASSED
tests/test_index.py::test_local_faiss_finds_itself PASSED
tests/test_service.py::test_known_objects_find_themselves PASSED
tests/test_service.py::test_service_matches_local_faiss PASSED
tests/test_service.py::test_wrong_dim_rejected_then_ok[shape0] PASSED
tests/test_service.py::test_wrong_dim_rejected_then_ok[shape1] PASSED
tests/test_service.py::test_wrong_dim_rejected_then_ok[shape2] PASSED
tests/test_service.py::test_hit_at_5_on_titles PASSED
9 passed in 16.84s
```

- `test_selection_is_reproducible` — повторный отбор из той же ревизии датасета даёт те же ID и тексты.
- `test_index_matches_catalog` — в индексе 100 000 записей, у каждой есть строка в каталоге.
- `test_known_objects_find_themselves` — **проверка 1**: 11 описаний из каталога кодируются заново,
  для каждого Triton возвращает пять целых ID, и первым — ID самой статьи.
- `test_service_matches_local_faiss` — один и тот же вектор даёт одинаковый ответ в локальном FAISS и в Triton.
- `test_wrong_dim_rejected_then_ok` — векторы формы [383], [385] и [2, 384] отклоняются, следующий корректный запрос проходит.
- `test_hit_at_5_on_titles` — **проверка 2**, см. ниже.

Ответ сервера на вектор неверной размерности:

```text
$ curl -s -X POST localhost:8000/v2/models/agnews_search/infer -H 'Content-Type: application/json' \
    -d '{"inputs":[{"name":"EMBEDDING","shape":[3],"datatype":"FP32","data":[1,2,3]}]}'
{"error":"[request id: <id_unknown>] unexpected shape for input 'EMBEDDING' for model 'agnews_search'. Expected [384], got [3]. "}
```

## Проверка 2: новые запросы, Hit@5

Запрос — заголовок статьи, а в индексе лежат только описания, так что заголовка в каталоге нет.
Подходящий ID — сама статья. 50 ID выбраны заранее (`make_queries.py`, seed 2026) и записаны в `tests/queries.json`.

**Hit@5 = 0.58** (29 из 50), Hit@1 = 0.42. Локальный FAISS и Triton дают одно и то же.

Почему не выше: заголовок короткий и часто не пересказывает новость, а близких статей на ту же тему в AG News много.
Часть заголовков на итальянском или с HTML-сущностями (`e&#39; dello skipper dello yacht…`) — английская модель на них работает плохо.

Разбор промаха — запрос `World leaders step up Mideast diplomacy`, ожидался ID 28242
(«The United Nations and Britain urged the deployment of peacekeepers in Lebanon…»):

```text
NEIGHBOR_IDS: [39235, 92519, 81603, 58251, 15795]
1. [39235] World Wants Changes from Bush to Open a New Era
2. [92519] Bush Appeals to Muslims in U.N. Speech
3. [81603] Bush to address UN assembly
4. [58251] North Korea and Iran Crises May Force the U.S. to Choose
5. [15795] Blair to be confirmed as Mideast envoy: report
```

Все пять — про мировых лидеров и дипломатию, а пятый — прямо про ближневосточного посланника.
В нужном описании нет слов «world leaders» и «diplomacy», зато есть Ливан, миротворцы и Россия.
Модель сопоставила тему запроса, а не конкретное событие — для такого короткого запроса это ожидаемо.

## Пример ответа с расшифровкой ID

```text
$ uv run python search_client.py --id 31415
query: Scandinavian airline SAS said its passenger traffic rose 2.9 percent last month from a year earlier but failed to keep up with capacity growth, prompting it to repeat cautious comments on competition and pricing pressure.
NEIGHBOR_IDS: [31415, 55843, 60793, 12023, 65997]
1. [31415] SAS November Traffic Up, Load Factor Falls
   Scandinavian airline SAS said its passenger traffic rose 2.9 percent last month from a year earlier but failed to keep up with capacity growth, prompting it to
2. [55843] Kelly: Perennial Winner Southwest In 14.1% Traffic Jump ...
   Southwest Airlines (nyse: LUV - news - people ) on Friday said its traffic jumped 14.1% in November. The discount carrier carried 9.6% more passengers during th
3. [60793] Air traffic seen recovering steadily
   Air traffic is seen increasing steadily worldwide in 2004, the International Air Transport Association said Wednesday. Passenger traffic for 2004 is expected to
4. [12023] Business Flying Seen Up 10 Pct in 2005
   Business travel by air is likely to increase by about 10 percent in 2005 after an initial recovery in 2004 but the uptick is seen aiding mainly low-cost carrier
5. [65997] Air France-KLM raises operating profit, shares fall
   The French airline Air France-KLM has reported a 7.8-percent rise in second-quarter operating profit owing to strong passenger traffic, but net profit slumped o
```

Первым идёт сама статья, дальше — другие новости о пассажирском трафике авиакомпаний.
