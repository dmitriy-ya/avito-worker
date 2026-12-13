"""Generate offline Report 2 gallery, including a full-resolution comparison viewer."""

import json

from photo_gallery import CSS, SCRIPT, render_photo
from study2 import CONTEXT, ORDER, ROOT
from study_render import FRAMES, GREYS, LIGHTS, MASKS

NOTES = {
    "4707": "Справа за рукавом у Lite осталась кошка. Сравните боковые швы.",
    "4711": "Сравните правый рукав и оттенок белой части при разном освещении.",
    "5346": "Справа у манжеты в итог вручную добавлена правка по маске SAM 2.",
    "5366": "На светлом фоне теряются участки выбеленного денима.",
    "4322": "Посмотрите на просвет между штанинами.",
    "5362": "У Lite над воротом и под левым рукавом остались фрагменты окружения.",
    "5090": "Внизу Lite захватила часть покрывала.",
    "4638": "Дополнительные подсказки SAM 2 вернули чёрный низ.",
    "4642": "После уточнения SAM 2 всё ещё теряет часть низа.",
    "5342": "Проверьте ворот и красную бирку.",
    "4629": "Поворот на 90° задан вручную. Сравните просвет слева.",
    "4164": "У тёмной ткани важны контуры пройм и читаемость принта.",
}


def card(n):
    stats = json.loads((ROOT / f"{n}.json").read_text())["final"]

    def photo(folder, label):
        return render_photo(ROOT, folder, f"IMG_{n}.jpg", label)

    def row(title, items):
        return (
            f'<details open><summary>{title}</summary><div class="methods">'
            + "".join(photo(k, v) for k, v in items.items())
            + "</div></details>"
        )

    context = n in CONTEXT
    grey = stats["grey"]
    label = "Весь кадр · мягкий свет" if context else f"General · каталог · серый {grey}"
    note = "Весь кадр сохранён вручную, без сегментации." if context else NOTES.get(n, "")
    result = f"""<article id="i{n}"><h2>IMG_{n}</h2><p class="note">{note}</p>
    <div class="pair"><div class="original">{photo("source", "Исходник")}</div>
    <div class="methods">{photo("final", label)}</div></div>"""
    if not context:
        result += row(
            "01 · Маска / без коррекции, центр 84%", {"mask-" + k: v for k, v in MASKS.items()}
        )
    result += row("02 · Свет / серый 192", LIGHTS)
    if not context or stats["box"] != [0, 0, 1600, 1600]:
        result += row(
            "03 · Серый фон / свет «Каталог»", {str(k): f"{v} · {k}" for k, v in GREYS.items()}
        )
    if not context:
        result += row("04 · Размещение / свет «Каталог», серый 192", FRAMES)
    return result + "</article>"


def build():
    numbers = ORDER + sorted(CONTEXT)
    links = " ".join(f'<a href="#i{n}">{n}</a>' for n in numbers)
    cards = "".join(map(card, numbers))
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Фото одежды · Исследование 02</title><style>{CSS}
    .pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
    .pair .methods{{grid-template-columns:1fr}} .original{{width:100%;margin:0}}
    .original img{{aspect-ratio:1}}
    summary{{cursor:pointer;padding:18px 0;color:var(--accent)}}
    details .methods{{grid-template-columns:repeat(auto-fit,minmax(min(204px,100%),1fr))}}
    nav{{display:flex;flex-wrap:wrap;gap:10px;margin:20px auto}}
    </style><header><h1>Свет и силуэт</h1>
    <p>Исследование 02 · 20 снимков. В каждой паре слева исходник, справа итог.
    Нажмите на вариант для сравнения с исходником. Полный размер откроется отдельно.</p>
    <nav>{links}</nav><button id="toggle">Только итоги</button></header>
    <main>{cards}</main>
    <dialog aria-labelledby="title"><div class="toolbar"><h2 id="title"></h2>
    <label>Масштаб <input type="range" min="100" max="300" step="25" value="100">
    <output>100%</output></label><form method="dialog"><button autofocus>Закрыть</button></form>
    </div><div class="comparison"></div></dialog><script>{SCRIPT}
    const toggle=document.querySelector('#toggle');
    toggle.onclick=()=>{{
      const hide=toggle.textContent==='Только итоги';
      document.querySelectorAll('details').forEach(d=>d.hidden=hide);
      toggle.textContent=hide?'Все варианты':'Только итоги';
    }};
    </script></html>"""
    if 'class="missing"' in page:
        raise ValueError("Incomplete render")
    (ROOT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build()
