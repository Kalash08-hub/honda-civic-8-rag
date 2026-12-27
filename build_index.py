"""Подготовка индекса. Запуск из папки проекта: python build_index.py"""
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(".env"))
EMBED = os.getenv("EMBEDDING_MODEL")
LLM = os.getenv("LLM_MODEL")
DOC = os.getenv("DOCUMENT_PREFIX", "")
QUERY = os.getenv("QUERY_PREFIX", "")


def connect():
    required = ["LLM_API_KEY", "LLM_BASE_URL", "EMBEDDING_MODEL", "LLM_MODEL"]
    missing = [key for key in required if not os.getenv(key, "").strip()]
    if missing:
        raise SystemExit("Заполните в .env поля " + ", ".join(missing))
    return OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])


def read_json(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))


def read_corpus():
    rows = read_json("corpus.json")
    if not (4 <= len(rows) <= 6 or 50 <= len(rows) <= 100):
        raise ValueError("Для пробы нужно 4–6 фрагментов, для сдачи 50–100")
    for row in rows:
        if not all(row[key].strip() for key in ("id", "text", "source")):
            raise ValueError("Пустое поле в корпусе")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Повторяется id")
    return rows


def embed(client, texts):
    result = client.embeddings.create(model=EMBED, input=texts, encoding_format="float")
    vectors = [None] * len(texts)
    # Порядок в ответе API может отличаться от порядка запроса.
    for item in result.data:
        i = item.index
        if not 0 <= i < len(texts) or vectors[i] is not None:
            raise ValueError("Ошибочный index в ответе модели")
        vectors[i] = item.embedding
    if not all(vectors):
        raise ValueError("Не все фрагменты получили векторы")
    return vectors


def check_index(rows, index):
    if len(rows) != len(index):
        raise ValueError("Размеры корпуса и индекса не совпали")
    for original, record in zip(rows, index):
        for key in ("id", "text", "source"):
            if original[key] != record[key]:
                raise ValueError("Изменился корпус. Запустите python build_index.py")
    matrix = np.array([r["embedding"] for r in index], dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or (np.linalg.norm(matrix, axis=1) == 0).any():
        raise ValueError("Некорректные векторы в индексе")
    return matrix.shape[1]


def build(client, rows):
    index = []
    # Первая фраза проверяет подключение. Остальные отправляем группами.
    for start in [0] + list(range(1, len(rows), 8)):
        batch = rows[:1] if start == 0 else rows[start:start + 8]
        vectors = embed(client, [DOC + r["text"] for r in batch])
        if start == 0:
            print("Число координат:", len(vectors[0]))
        for row, vector in zip(batch, vectors):
            index.append(dict(row, embedding=vector))
    check_index(rows, index)
    return index


def settings():
    # Сравниваем только параметры, влияющие на сохранённые векторы.
    return {"embedding_model": EMBED, "document_prefix": DOC}


def save_index(rows, index):
    temp = Path("index.json.tmp")
    temp.write_text(json.dumps(index, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    check_index(rows, read_json(temp))
    temp.replace("index.json")
    Path(".index_config.json").write_text(json.dumps(settings()), encoding="utf-8")
    print("Записей в индексе:", len(index))


if __name__ == "__main__":
    client = connect()
    corpus = read_corpus()
    save_index(corpus, build(client, corpus))
