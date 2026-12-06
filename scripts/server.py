"""Explicit SSH connectivity check over an existing ZeroTier network; no deployment."""

import argparse
import subprocess


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-alias", default="avito-worker-server")
    parser.add_argument("--check", action="store_true", help="Actually connect and run hostname")
    args = parser.parse_args(argv)
    if not args.ssh_alias or args.ssh_alias.startswith("-"):
        parser.error("SSH alias must be nonempty and must not begin with '-'")
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
               "-o", "StrictHostKeyChecking=yes", args.ssh_alias, "hostname"]
    if not args.check:
        print("Preview only. Configure deploy/ssh_config.example, then run with --check.")
        print(" ".join(command))
        return 0
    try:
        return subprocess.run(command, check=False, timeout=20).returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"SSH connection failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
