# Самостоятельная проверка этапов

Все команды выполнять в терминале из корня проекта:

```sh
cd /Users/dmitriy/avito-worker
```

## Этап 1: окружение

1. Установить строго зафиксированные зависимости:
   ```sh
   uv sync --frozen --extra dev
   ```
2. Выполнить диагностику:
   ```sh
   .venv/bin/python -m avito_worker doctor
   ```
   Ожидается `status: ok`, `network_used: false`, `configuration: ok`, `storage: ok`.
   До инициализации базы `database_schema: not_initialized` нормально. Если токены не заданы,
   `bot_credentials: missing_or_invalid` нормально для офлайн-разработки, но бот не запустится.
3. Проверить автоматические тесты этапа:
   ```sh
   .venv/bin/python -m pytest tests/unit/test_environment.py tests/unit/test_cli.py -v
   .venv/bin/ruff check .
   ```
   Нет ошибок; тесты не используют реальные секреты, независимо от твоего `.env`.
4. Проверить остановку:
   ```sh
   .venv/bin/python -m avito_worker runtime-check --seconds 2
   ```
   Ожидается `runtime_check_started`, затем `runtime_check_stopped`, код завершения 0.
5. Проверить второй экземпляр: в одном терминале запусти `runtime-check` без `--seconds`,
   во втором — ту же команду. Второй откажет с `Another instance is already running`.
   Нажми Ctrl+C в первом, повтори запуск: блокировка освободилась.

`runtime-check` не принимает фото и не отправляет сообщения, это только проверка запуска,
блокировки и остановки. Полный runtime подключается на этапе 3.
