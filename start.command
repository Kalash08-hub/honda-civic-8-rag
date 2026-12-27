#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -f .env ]; then
    cp .env.example .env
fi
if cmp -s .env .env.example; then
    echo "Заполните четыре верхних поля в .env и запустите ещё раз."
    echo "Скрытые файлы в Finder показывает сочетание Cmd + Shift + точка."
    exit 1
fi
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import numpy, dotenv, openai; from openai.resources.responses import Responses' 2>/dev/null; then
    .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python ask.py
