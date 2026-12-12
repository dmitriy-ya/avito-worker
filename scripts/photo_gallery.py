"""Build the local photo-study gallery from JPEGs already on disk."""

import argparse
import json
from html import escape
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageOps

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "photo-study"

CSS = """
:root { color-scheme: dark; font: 16px/1.5 system-ui, sans-serif; color: #edece7;
        background: #17191c; --muted: #bcbcb7; --line: #44474b; --accent: #ffce91; }
* { box-sizing: border-box; }
body { margin: 0; }
header, main { width: min(1120px, calc(100% - 32px)); margin: auto; }
header { padding: clamp(42px, 8vw, 104px) 0 32px; border-bottom: 1px solid var(--line); }
h1, h2, p, figure { margin: 0; }
h1 { font-size: clamp(2.4rem, 7vw, 5rem); line-height: 1; letter-spacing: -.055em; }
header p { color: var(--muted); margin-top: 20px; }
article { padding: 38px 0; border-bottom: 1px solid var(--line); }
article h2 { font-size: 1.5rem; margin-bottom: 14px; }
.note { max-width: 70ch; margin: 0 0 20px; white-space: pre-wrap; color: var(--accent); }
.original { width: min(100%, 520px); margin: 0 auto 24px; }
.methods, .comparison { display: grid; gap: 16px; }
.methods { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.methods > div { display: grid; align-content: start; gap: 16px; }
figure, .missing { background: #24272b; border: 1px solid var(--line); border-radius: 12px;
                   overflow: hidden; }
figcaption, .missing { padding: 12px 14px; }
figcaption a { display: block; font-size: .85rem; margin-top: 3px; }
a { color: var(--accent); text-underline-offset: .2em; }
a:focus-visible, button:focus-visible, input:focus-visible { outline: 2px solid var(--accent);
                                                             outline-offset: -2px; }
.preview { display: block; cursor: zoom-in; }
.preview img { display: block; width: 100%; aspect-ratio: 1; object-fit: contain;
               background: #101113; }
.original img { aspect-ratio: 5 / 4; }
.preview:hover img { opacity: .9; }
.missing p { margin-top: 6px; color: var(--muted); }
dialog { background: #1d2023; color: inherit; border: 1px solid var(--line); border-radius: 12px;
         padding: 16px; width: min(1380px, calc(100% - 24px)); max-width: none; }
dialog::backdrop { background: #000c; }
.toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px;
           margin-bottom: 12px; }
.toolbar h2 { font-size: 1.2rem; margin-right: auto; }
.toolbar label { display: inline-flex; align-items: center; gap: 8px; }
input, button { accent-color: var(--accent); }
output { min-width: 3em; }
button { font: inherit; color: inherit; border: 1px solid var(--line); background: #303338;
         padding: 5px 12px; border-radius: 6px; cursor: pointer; }
.comparison { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.comparison.single { grid-template-columns: minmax(0, 1fr); }
.viewport { display: block; overflow: auto; background: #101113; height: min(62vh, 680px); }
.viewport img { display: block; width: var(--zoom, 100%); height: var(--zoom, 100%);
                object-fit: contain; }
@media (max-width: 690px) {
  .methods { grid-template-columns: minmax(0, 1fr); }
  .comparison { gap: 8px; }
  .comparison figcaption { padding: 8px; font-size: .85rem; }
}
"""

SCRIPT = """
const dialog = document.querySelector('dialog');
const comparison = dialog.querySelector('.comparison');
const zoom = dialog.querySelector('input');
const percentage = dialog.querySelector('output');

function updateZoom() {
  comparison.style.setProperty('--zoom', zoom.value + '%');
  percentage.textContent = zoom.value + '%';
}

function comparisonPane(preview) {
  const pane = document.createElement('figure');
  const viewport = document.createElement('div');
  viewport.className = 'viewport';
  viewport.tabIndex = 0;
  viewport.setAttribute('aria-label', preview.firstElementChild.alt);
  const image = new Image();
  image.alt = preview.firstElementChild.alt;
  image.src = preview.href;
  viewport.append(image);
  pane.append(viewport, preview.nextElementSibling.cloneNode(true));
  return pane;
}

document.querySelectorAll('.preview').forEach(preview => {
  preview.addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const card = preview.closest('article');
    const original = card.querySelector('.original .preview');
    const result = preview === original ? card.querySelector('.methods .preview') : preview;
    dialog.querySelector('h2').textContent = card.querySelector('h2').textContent;
    comparison.replaceChildren(comparisonPane(original));
    comparison.classList.toggle('single', !result);
    if (result) comparison.append(comparisonPane(result));
    zoom.value = 100;
    updateZoom();
    dialog.showModal();
  });
});

zoom.addEventListener('input', updateZoom);
dialog.addEventListener('close', () => comparison.replaceChildren());
"""


def build_thumbnail(source: Path, preview: Path) -> None:
    with Image.open(source) as image:
        oriented = ImageOps.exif_transpose(image)
        oriented.thumbnail((800, 800), Image.Resampling.LANCZOS)
        preview.parent.mkdir(parents=True, exist_ok=True)
        oriented.convert("RGB").save(preview, format="JPEG", quality=86, optimize=True)


def render_photo(root: Path, folder: str, name: str, label: str) -> str:
    source = root / folder / name
    if not source.is_file():
        return f'<div class="missing"><strong>{label}</strong><p>Недоступно</p></div>'
    preview = Path("thumbnails") / folder / name
    build_thumbnail(source, root / preview)
    full_url = quote(source.relative_to(root).as_posix())
    preview_url = quote(preview.as_posix())
    return f"""<figure>
      <a class="preview" href="{full_url}" aria-label="Увеличить — {label}">
        <img src="{preview_url}" alt="{label}" loading="lazy" decoding="async">
      </a>
      <figcaption>{label}<a href="{full_url}" target="_blank" rel="noopener">
        Полный размер</a></figcaption>
    </figure>"""


def render_card(root: Path, source: Path, note: str) -> str:
    original = render_photo(root, "source", source.name, "Исходник")
    hybrid = render_photo(root, "hybrid", source.name, "IS-Net + фон Photoroom")
    studio = render_photo(root, "studio", source.name, "Photoroom Image Editing")
    generated = render_photo(root, "generated", source.name, "Photoroom · Edit With AI")
    local = ""
    if (root / "local" / source.name).is_file():
        local = render_photo(
            root, "local", source.name, "Локально · IS-Net"
        )
    biref = render_photo(root, "biref", source.name, "Локально · BiRefNet Lite")
    best = render_photo(root, "selection", source.name, "Выбор для сравнения · без генерации")
    comment = f'<p class="note">{escape(note)}</p>' if note else ""
    return f"""<article>
      <h2>{escape(source.stem)}</h2>
      {comment}
      <div class="original">{original}</div>
      <div class="methods"><div>{hybrid}</div><div>{studio}</div>
        <div>{generated}</div></div>
      <div class="methods" style="margin-top:16px">{local}{biref}{best}</div>
    </article>"""


def build_gallery(root: Path) -> None:
    sources = sorted(path for path in (root / "source").glob("IMG_*.jpg") if path.is_file())
    if not sources:
        raise ValueError(f"В {root / 'source'} нет исходников IMG_*.jpg")
    notes_path = root / "notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    if not isinstance(notes, dict) or any(not isinstance(note, str) for note in notes.values()):
        raise ValueError("notes.json должен содержать объект с текстовыми заметками")
    cards = "\n".join(render_card(root, source, notes.get(source.stem, "")) for source in sources)
    page = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Сравнение обработки фото</title>
  <style>{CSS}</style>
</head>
<body>
  <header>
    <h1>Сравнение обработки фото</h1>
    <p>{len(sources)} исходников · 3 режима Photoroom Sandbox и 2 локальные модели.
    Внизу справа — отбор из локальных результатов, местами с ручной правкой маски.
    Нажмите на фото, чтобы рассмотреть детали.</p>
  </header>
  <main>{cards}</main>
  <dialog aria-labelledby="comparison-title">
    <div class="toolbar">
      <h2 id="comparison-title"></h2>
      <label>Масштаб <input type="range" min="100" max="300" step="25" value="100">
        <output>100%</output></label>
      <form method="dialog"><button autofocus>Закрыть</button></form>
    </div>
    <div class="comparison"></div>
  </dialog>
  <script>{SCRIPT}</script>
</body>
</html>
"""
    (root / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="Local photo study directory"
    )
    args = parser.parse_args()
    try:
        build_gallery(args.root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
