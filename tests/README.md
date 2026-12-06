# Проверки

Установка: `uv sync --frozen --extra dev`.
Все офлайн-тесты: `.venv/bin/python -m pytest`.
Статический анализ: `.venv/bin/ruff check .`.

Тесты этапа 1: `tests/unit/test_environment.py` и `tests/unit/test_cli.py`.
Дальнейшие тесты добавляются вместе с реализацией; README в каталогах не являются тестами.
Настоящие токены, сеть и личные данные не используются в автоматических проверках.
Ручные инструкции — `docs/CHECKS.md`.
