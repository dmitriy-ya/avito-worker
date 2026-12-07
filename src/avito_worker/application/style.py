"""Load bounded, local references and keep the held-out texts out of requests."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from pathlib import Path


def prompt(name: str) -> str:
    return (files("avito_worker") / "prompts" / f"{name}.md").read_text(encoding="utf-8").strip()


def fingerprint(value: str) -> str:
    return sha256(value.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class StyleCorpus:
    train: tuple[str, ...]
    holdout: tuple[str, ...]
    holdout_files: tuple[str, ...] = ()


def _read_examples(directory: Path) -> dict[str, tuple[Path, str]]:
    if directory.is_symlink() or not directory.is_dir():
        return {}
    examples = {}
    for path in sorted(directory.iterdir()):
        if path.stem.casefold() in {"important", "readme"}:
            continue
        if path.suffix.lower() not in {".txt", ".md"} or path.is_symlink() or not path.is_file():
            continue
        if path.stat().st_size > 32_000:
            continue
        try:
            content = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            continue
        title, _, body = content.partition("\n")
        if title.strip() and body.strip():
            key = fingerprint(" ".join(content.split()).casefold())
            examples[key] = (path, content)
    return examples


def load_corpus(directory: Path) -> StyleCorpus:
    holdout = _read_examples(directory / "holdout")
    train = _read_examples(directory / "train")
    for key, example in _read_examples(directory).items():
        target = holdout if int(key, 16) % 3 == 0 else train
        target.setdefault(key, example)
    held_out = [entry for _, entry in sorted(holdout.items())]
    return StyleCorpus(
        tuple(text for key, (_, text) in sorted(train.items()) if key not in holdout),
        tuple(text for _, text in held_out),
        tuple(str(path.relative_to(directory)) for path, _ in held_out),
    )


def style_instructions(variant: str) -> str:
    return "\n\n".join((prompt("title"), prompt("description"), prompt(f"style_{variant.lower()}")))
