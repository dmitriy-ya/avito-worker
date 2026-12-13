"""Explicit composition root. Default diagnostics never contact external services."""

import argparse
import asyncio
import json
from pathlib import Path

from aiogram.exceptions import TelegramAPIError
from pydantic import ValidationError
from pydantic_settings.exceptions import SettingsError

from avito_worker.adapters.telegram.connectivity import WebhookConfiguredError, explain_error
from avito_worker.cli_storage import add_storage_commands, run_storage
from avito_worker.config import LocalInferenceUnavailableError, Settings
from avito_worker.diagnostics import doctor
from avito_worker.logging import configure_logging
from avito_worker.runtime import AlreadyRunningError, lifecycle_check


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Personal Telegram listing assistant")
    parser.add_argument("--env-file", default=".env", help="Explicit configuration file")
    sub = parser.add_subparsers(dest="command")
    doctor_parser = sub.add_parser("doctor", help="Configuration/storage/schema checks")
    doctor_parser.add_argument(
        "--telegram", action="store_true", help="Also check Telegram API without reading updates"
    )
    doctor_parser.add_argument(
        "--openrouter", action="store_true", help="Verify OpenRouter key without model inference"
    )
    check = sub.add_parser("runtime-check", help="Offline lifecycle and single-instance check")
    check.add_argument("--seconds", type=float, default=None)
    bot = sub.add_parser("bot", help="Start Telegram polling (requires configured credentials)")
    bot.add_argument("--photos-only", action="store_true", help="Isolated General photo workflow")
    style_check = sub.add_parser(
        "style-check", help="Count usable training and held-out examples offline",
    )
    style_check.add_argument("--references", action="store_true", help="List reference numbers")
    style_eval = sub.add_parser("style-evaluate", help="Prepare or explicitly run comparison A/B/C")
    style_eval.add_argument("cases", type=Path)
    style_eval.add_argument("--live", action="store_true", help="Call the configured paid API")
    sub.add_parser("setup-owner", help="Pair your own private Telegram chat (uses network)")
    add_storage_commands(sub)
    args = parser.parse_args(argv)
    try:
        settings = Settings(_env_file=args.env_file)
        if args.command == "style-check":
            from avito_worker.application.style import load_corpus

            corpus = load_corpus(settings.data_dir / "style")
            report = {
                "training_examples": len(corpus.train), "held_out_examples": len(corpus.holdout),
                "variant": settings.style_variant,
            }
            if args.references:
                report["references"] = dict(enumerate(corpus.holdout_files, 1))
            print(json.dumps(report, ensure_ascii=False))
            return 0
        if args.command == "style-evaluate":
            from avito_worker.style_cli import run_style_evaluation

            return run_style_evaluation(settings, args.cases, args.live)
        if args.command in (None, "doctor"):
            report, code = doctor(settings)
            if getattr(args, "telegram", False):
                from avito_worker.diagnostics import check_telegram

                report["network_used"] = True
                result = asyncio.run(check_telegram(settings))
                report["checks"]["telegram"] = result
                if result["status"] != "ok":
                    report["status"], code = "error", 1
            if getattr(args, "openrouter", False):
                from avito_worker.diagnostics import check_openrouter

                report["network_used"] |= bool(settings.openrouter_api_key)
                result = asyncio.run(check_openrouter(settings))
                report["checks"]["openrouter_key"] = result
                if result["status"] != "ok":
                    report["status"], code = "error", 1
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return code
        if args.command in ("db", "item", "stage"):
            if args.command == "stage":
                configure_logging()
            return run_storage(args, settings)
        configure_logging(settings.data_dir / "logs" if args.command == "bot" else None)
        if args.command == "runtime-check":
            if args.seconds is not None and (args.seconds <= 0 or args.seconds > 86400):
                parser.error("--seconds must be in (0, 86400]")
            asyncio.run(lifecycle_check(settings, args.seconds))
            return 0
        if args.command == "setup-owner":
            from avito_worker.adapters.telegram.onboarding import setup_owner

            return asyncio.run(setup_owner(settings))
        settings.validate_bot_credentials()
        from avito_worker.adapters.telegram.runtime import run

        if args.photos_only:
            settings.photos_only = True
        asyncio.run(run(settings))
        return 0
    except (ValidationError, SettingsError):
        # Pydantic error strings may contain raw secret input. Never print them.
        print("Configuration error: check AW_ values in your environment file.")
        return 2
    except AlreadyRunningError:
        print("Another instance is already running. Stop it before starting this one.")
        return 2
    except NotImplementedError:
        print("Bot runtime is not implemented yet; use runtime-check for offline verification.")
        return 2
    except KeyError:
        print("Item not found. Check the ID and data directory.")
        return 2
    except WebhookConfiguredError:
        print("У бота настроен webhook. Long polling недоступен; webhook автоматически не удалён.")
        return 2
    except TelegramAPIError as error:
        print(explain_error(error))
        return 2
    except LocalInferenceUnavailableError as error:
        print(str(error))
        return 2
    except (ValueError, OSError):
        print("Startup failed: check credentials, data directory and permissions.")
        return 2
    except KeyboardInterrupt:
        return 0
