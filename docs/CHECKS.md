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

## Этап 2: хранилище и независимые этапы

Сначала автоматические проверки:

```sh
.venv/bin/python -m pytest tests/integration/test_storage.py tests/integration/test_storage_pipeline.py tests/integration/test_storage_cli.py -v
```

Ожидается 16 пройденных проверок: сохранение после перезапуска, rollback, версии, безопасные
пути, неизменяемые оригиналы, кеш, ошибка/повтор, одновременные попытки и устаревшие результаты.

Для ручной демонстрации используй отдельный каталог, чтобы не смешать тестовые вещи с реальными.
В отдельном терминале из корня проекта:

```sh
export AW_DATA_DIR="$(mktemp -d /tmp/avito-worker-check.XXXXXX)"
.venv/bin/python -m avito_worker db init
.venv/bin/python -m avito_worker item new --owner-id 1
```

В первом ответе ожидается `schema_version: 1`. Во втором скопируй `id` карточки.
Подставь его вместо `ITEM_ID`:

```sh
.venv/bin/python -m avito_worker item show ITEM_ID
.venv/bin/python -m avito_worker stage run ITEM_ID --name photos --fake
.venv/bin/python -m avito_worker stage run ITEM_ID --name photos --fake
.venv/bin/python -m avito_worker stage run ITEM_ID --name photos --fake --force
```

Каждая команда — новый процесс: карточка сохраняется, два обычных запуска возвращают
одинаковый ID попытки, `--force` — новый ID. Результат с `status: succeeded` содержит
`implementation_version: fake-demo-v1`. В выходном JSON-файле записано `fake: true`.
Этот адаптер проверяет конвейер и не обрабатывает изображения. Без `--fake` пока будет отказ.
После проверки закрой отдельный терминал либо выполни `unset AW_DATA_DIR`.
