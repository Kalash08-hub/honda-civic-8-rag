"""Поиск по руководству и два независимых ответа одной модели."""
from pathlib import Path

import numpy as np

from build_index import (LLM, QUERY, build, check_index, connect, embed,
                         read_corpus, read_json, save_index, settings)

INSTRUCTION = (
    "Ответь по-русски кратко на вопрос о Honda Civic VIII седан. "
    "Если даны фрагменты, используй только их. Сверь условие в вопросе "
    "с текстом и укажи источник факта в квадратных скобках, например [F07]. "
    "Если данных недостаточно, скажи, чего именно не хватает. "
    "Если дан только вопрос, отвечай по своим знаниям без ссылок."
)
LIMIT = 320


def search(client, index, question):
    query = np.array(embed(client, [QUERY + question])[0])
    matrix = np.array([row["embedding"] for row in index])
    if query.shape != (matrix.shape[1],) or not np.isfinite(query).all() or not np.linalg.norm(query):
        raise ValueError("Проверьте модель и пересоберите индекс")
    scores = (matrix @ query) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
    # Сортируем исходные оценки. Округление используется только при выводе.
    return sorted(zip(scores, index), key=lambda pair: pair[0], reverse=True)


def answer(client, prompt):
    response = client.responses.create(
        model=LLM, input=prompt, instructions=INSTRUCTION,
        temperature=0, max_output_tokens=LIMIT
    )
    if not response.output_text.strip() or response.status == "incomplete":
        raise ValueError("Модель вернула пустой или незавершённый ответ. Проверьте лимиты.")
    if response.usage and response.usage.total_tokens > 4000:
        raise ValueError("Превышен бюджет 4000 токенов")
    return response.output_text


def compare(client, question, top, count=None):
    excerpts = []
    for score, row in top:
        print(f'{row["id"]} | {score:.3f} | {row["source"]}')
        excerpts.append(f'[{row["id"]}] {row["text"]}')
    prompt = "Фрагменты:\n" + "\n\n".join(excerpts) + "\n\nВопрос: " + question
    print("Инструкция:", INSTRUCTION)
    print("Запрос с RAG:", prompt)
    if count and count(INSTRUCTION) + count(prompt) + LIMIT + 64 > 4000:
        raise ValueError("Запрос с резервом на ответ превышает бюджет")
    rag = answer(client, prompt)
    print("С RAG:", rag)
    print("Запрос без RAG:", question)
    plain = answer(client, question)
    print("Без RAG:", plain)
    return rag, plain


def main():
    client = connect()
    rows = read_corpus()
    config = Path(".index_config.json")
    # Первый запуск с личным .env не должен использовать чужие векторы.
    try:
        index = read_json("index.json")
        check_index(rows, index)
        rebuild = read_json(config) != settings()
    except (FileNotFoundError, KeyError, ValueError):
        rebuild = True
    if rebuild:
        print("Подготовка индекса для вашей модели…")
        index = build(client, rows)
        save_index(rows, index)
    while True:
        question = input("Вопрос (Enter для выхода): ").strip()
        if not question:
            break
        top = search(client, index, question)[:3]
        compare(client, question, top)


if __name__ == "__main__":
    main()
