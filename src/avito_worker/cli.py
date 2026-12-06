"""Offline scaffold entry point; no implicit network calls or credential reads."""

import argparse
import json
from zoneinfo import ZoneInfo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Telegram listing assistant scaffold")
    parser.add_argument("command", choices=("doctor", "bot"), nargs="?", default="doctor")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        ZoneInfo("Europe/Moscow")
        print(json.dumps({
            "status": "scaffold",
            "timezone": "Europe/Moscow",
            "network_used": False,
            "bot_implemented": False,
            "note": "Only the CLI smoke check is implemented; see docs/IMPLEMENTATION_PLAN.md",
        }, ensure_ascii=False, indent=2))
        return 0
    print("Bot runtime is not implemented yet. Follow docs/IMPLEMENTATION_PLAN.md, steps 1–3.")
    return 2
