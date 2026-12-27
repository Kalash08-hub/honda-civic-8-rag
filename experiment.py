"""Проверка на пяти записях, полный эксперимент и протокол ответов."""
import os
import re
from pathlib import Path

from ask import LIMIT, compare, search
from build_index import (DOC, EMBED, LLM, QUERY, build, check_index, connect,
                         read_corpus, read_json, save_index)

SOURCE = "Honda Civic 4D. Руководство по эксплуатации"
PDF = "https://auto.honda.ru/upload/iblock/9ed/9ed2181339b5e62991ffbbcec9d9b86e.pdf"
LIGHT = "При включённом наружном освещении потянуть комбинированный рычаг к себе."
# Эталоны зафиксированы до эксперимента. Они не передаются модели.
CASES = [
    ("Прямой вопрос", "Как одновременно включить омыватели ветрового стекла и фар?",
     LIGHT, ["F01"]),
    ("Переформулировка", "Хочу одним движением помыть и лобовое, и фары. Что включить и куда потянуть рычаг?",
     LIGHT, ["F01"]),
    ("Похожие условия", "Что означает мигание индикатора VSA во время движения?",
     "В этот момент система стабилизации работает. Постоянное свечение при отключении и совместное включение с сигнализатором неисправности — другие случаи.",
     ["F03", "F51"]),
    ("Вне корпуса", "Какая маркировка у батарейки пульта дистанционного управления центральным замком Honda Civic VIII седан?",
     "В корпусе не указан тип элемента питания пульта. Ожидается сообщение о нехватке данных.", [])
]


def tokenizer(key):
    name = os.getenv(key)
    if not name:
        return None
    from tokenizers import Tokenizer
    if Path(name).is_file():
        model = Tokenizer.from_file(name)
    else:
        model = Tokenizer.from_pretrained(name)
    model.no_truncation()
    model.no_padding()
    return lambda text: len(model.encode(text).ids)


def check_tokens(rows, count, prefix, key):
    if not count:
        return f"Подсчёт {key} пропущен. Для проверки укажите токенизатор."
    lengths = [(count(prefix + r["text"]), r["id"]) for r in rows]
    size, code = max(lengths)
    if size > 2000:
        raise ValueError(f"{code} превышает 2000 токенов")
    return f"{os.environ[key]} — максимум {size} токенов ({code}), минимум {min(lengths)[0]}."


def extract(row, question):
    sentences = re.split(r"(?<=[.!?])\s+(?=[А-ЯA-Z])|\n", row["text"])
    if row["id"] == "F01":
        return " ".join(sentences[1:3])
    if row["id"] == "F03":
        return next(s for s in sentences if "Мигающий" in s).split(" 3.")[0]
    if row["id"] == "F51":
        return next(s for s in sentences if "индикатор VSA мигает" in s)
    if row["id"] in {"F29", "F06"}:
        return sentences[1]
    if row["id"] in {"F30", "F31", "F09", "F04"}:
        return sentences[2]
    words = set(re.findall(r"\w{4,}", question.lower()))
    return max(sentences, key=lambda s: len(words.intersection(re.findall(r"\w+", s.lower()))) if len(s) > 30 else -1)


def protocol(client, index, case, count):
    title, question, expected, ids = case
    ranked = search(client, index, question)
    top = ranked[:3]
    rag, plain = compare(client, question, top, count)
    lines = ["## " + title, "**Вопрос**  " + question, "**Ожидание**  " + expected,
             "| ID | Сходство | Источник | Выдержка |", "|---|---:|---|---|"]
    for score, row in top:
        name, url = row["source"].rsplit(" ", 1)
        quote = extract(row, question).replace("|", "\\|")
        lines.append(f'| {row["id"]} | {score:.3f} | [{name}]({url}) | {quote} |')
    table = "\n".join(lines[3:])
    lines = lines[:3] + [table, "**С RAG**", rag, "**Без RAG**", plain]
    if ids:
        for code in ids:
            position = next(i for i, (_, r) in enumerate(ranked, 1) if r["id"] == code)
            result = "попал в тройку" if position <= 3 else "не попал в тройку"
            lines.append(f"Эталон {code} занял место {position} и {result}.")
    else:
        lines.append(f"Внешняя проверка по [с. 103]({PDF}#page=107), отсутствующей в корпусе. Маркировка — CR1616.")
    refs = set(re.findall(r"\[(F\d+)\]", rag))
    given = {r["id"] for _, r in top}
    lines.append("Ссылки на выданные фрагменты — " + (", ".join(sorted(refs & given)) or "нет") + ".")
    if refs - given:
        lines.append("Не передавались модели — " + ", ".join(sorted(refs - given)) + ".")
    return "\n\n".join(lines)


def main():
    client = connect()
    rows = read_corpus()
    if len(rows) < 50:
        raise SystemExit("Для эксперимента нужен полный корпус")
    encoder = tokenizer("EMBEDDING_TOKENIZER")
    generator = tokenizer("LLM_TOKENIZER")
    notes = [check_tokens(rows, encoder, DOC, "EMBEDDING_TOKENIZER"),
             check_tokens(rows, generator, "", "LLM_TOKENIZER")]
    print(*notes, sep="\n")
    small = build(client, rows[:5])
    first = search(client, small, CASES[0][1])[:3]
    preview = ", ".join(f'{r["id"]} ({s:.3f})' for s, r in first)
    for score, row in first:
        print(row["id"], f"{score:.3f}", row["source"], row["text"])
    save_index(rows, build(client, rows))
    index = read_json("index.json")
    dim = check_index(rows, index)
    report = ["# Эксплуатация и обслуживание Honda Civic 8 седан",
              f"[{SOURCE}]({PDF}). В корпусе {len(rows)} фрагментов.",
              f"Эмбеддинги — {EMBED}, размерность {dim}. Генерация — {LLM}. "
              f"Температура 0, максимум {LIMIT} токенов на ответ.",
              f"Префиксы запроса и документа: {QUERY!r}, {DOC!r}.",
              *notes, "На первых пяти фрагментах ожидался F01. Найдены " + preview + "."]
    # Новый запуск не перезаписывает проверенный вручную разбор.
    path = Path("report.local.md") if Path("report.md").exists() else Path("report.md")
    for case in CASES:
        report.append(protocol(client, index, case, generator))
        path.write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print("Протокол:", path)


if __name__ == "__main__":
    main()
