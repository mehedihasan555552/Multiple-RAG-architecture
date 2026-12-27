"""Builds the README images and docs/architectures.md from the real thing: compiled graphs, benchmark
results and live runs.

    uv run --group assets python scripts/render_images.py [name ...]

Needs the sample data (manage.py seed_demo), the results (manage.py evaluate --save
docs/results/benchmark.json) and Google Chrome, which turns the pages into PNG files.
"""

import base64
import html
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

from PIL import Image  # noqa: E402

from apps.evaluation.use_cases import USE_CASES  # noqa: E402
from apps.rag.architectures import ARCHITECTURES  # noqa: E402
from apps.rag.engine import answer_question  # noqa: E402

OUT = ROOT / "docs" / "images"
USE_CASES_BY_NAME = {case.name: case for case in USE_CASES}
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

INK, MUTED, LINE, PLANE = "#191919", "#5c6670", "#d5dae0", "#f6f8fa"
ROLES = {  # fill, border
    "decide": ("#dcebfd", "#257de0"),
    "retrieve": ("#d5f3ea", "#00a07f"),
    "prepare": ("#ffffff", "#a9b2bc"),
    "answer": ("#22303f", "#22303f"),
}
BLUES = ["#eaf3fe", "#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]

STYLE = f"""
* {{ box-sizing: border-box; margin: 0; }}
body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: {INK}; background: transparent; }}
.page {{ width: 1200px; background: {PLANE}; border: 1px solid {LINE}; border-radius: 18px; padding: 34px 36px; }}
h1 {{ font-size: 30px; letter-spacing: -0.4px; }}
.sub {{ font-size: 18px; color: {MUTED}; margin-top: 6px; line-height: 1.45; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; }}
"""


def render(name: str, body: str, style: str = "", width: int = 1280, height: int = 2600) -> None:
    """Take a screenshot with a transparent background and crop it to what was drawn."""
    page = f"<!doctype html><meta charset='utf-8'><style>{STYLE}{style}</style><body>{body}</body>"
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "page.html", Path(folder) / "page.png"
        source.write_text(page, encoding="utf-8")
        capture(source.as_uri(), target, width, height, folder, "--default-background-color=00000000")
        with Image.open(target) as image:
            cropped = image.crop(image.getbbox())
    OUT.mkdir(parents=True, exist_ok=True)
    cropped.save(OUT / f"{name}.png", optimize=True)
    print(f"{name}.png {cropped.width}x{cropped.height}")


def capture(url: str, target: Path, width: int, height: int, profile: str, *extra: str) -> None:
    command = [
        CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", f"--user-data-dir={profile}/chrome",
        "--force-device-scale-factor=2", f"--window-size={width},{height}",
        f"--screenshot={target}", *extra, url,
    ]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True, timeout=90)


# --- The nine graphs --------------------------------------------------------------------------------

# Position (column, row) and role of every node. Edges are taken from the compiled graph.
LAYOUTS = {
    "naive": {"retrieve": (0, 0, "retrieve"), "generate": (1, 0, "answer")},
    "advanced": {
        "rewrite_query": (0, 0, "decide"), "choose_filters": (1, 0, "decide"), "hybrid_search": (2, 0, "retrieve"),
        "rerank": (0, 1.1, "prepare"), "compress": (1, 1.1, "prepare"), "generate": (2, 1.1, "answer"),
    },
    "modular": {"plan": (0, 0, "decide"), "run_module": (1, 0, "retrieve"), "fuse": (2, 0, "prepare"), "generate": (3, 0, "answer")},
    "agentic": {"search": (0, 0, "retrieve"), "decide": (1, 0, "decide"), "generate": (2, 0, "answer")},
    "graph": {
        "link_entities": (0, 0.55, "decide"), "traverse": (1, 0, "retrieve"), "add_sources": (2, 0, "retrieve"),
        "search_text": (1, 1.1, "retrieve"), "generate": (3, 0.55, "answer"),
    },
    "corrective": {
        "retrieve": (0, 0, "retrieve"), "grade": (1, 0, "decide"), "correct": (1, 1.1, "retrieve"),
        "refine": (2, 0, "prepare"), "generate": (3, 0, "answer"),
    },
    "self": {
        "assess_need": (0, 0.85, "decide"), "answer_directly": (1, 0, "answer"), "retrieve": (1, 0.85, "retrieve"),
        "filter_relevant": (2, 0.85, "decide"), "generate": (3, 0.85, "answer"), "critique": (3, 1.95, "decide"),
        "rewrite": (1, 1.95, "decide"), "decline": (2, 1.95, "answer"),
    },
    "adaptive": {
        "classify": (0, 1.32, "decide"), "direct": (1.35, 0, "answer"), "vector_rag": (1.35, 0.66, "retrieve"),
        "keyword": (1.35, 1.32, "retrieve"), "agentic_rag": (1.35, 1.98, "retrieve"), "graph_rag": (1.35, 2.64, "retrieve"),
        "generate": (2.5, 1.32, "answer"),
    },
    "multimodal": {
        "choose_modalities": (0, 0, "decide"), "search_modality": (1, 0, "retrieve"), "rank": (2, 0, "prepare"),
        "widen": (2, 1.1, "retrieve"), "generate": (3, 0, "answer"),
    },
}  # fmt: skip
NAMES = {
    "run_module": "Run module", "answer_directly": "Answer directly", "choose_modalities": "Choose formats",
    "search_modality": "Search format", "direct": "Direct answer", "vector_rag": "Vector RAG", "keyword": "Keyword search",
    "agentic_rag": "Agentic RAG", "graph_rag": "Graph RAG", "critique": "Critique draft", "filter_relevant": "Filter relevant",
    "assess_need": "Is it needed?", "correct": "Search again", "widen": "Widen search",
}  # fmt: skip
PARALLEL = {"run_module": "vector, keyword, SQL, graph", "search_modality": "text, table, chart, audio ..."}
CELL_W, CELL_H, BOX_W, BOX_H = 137, 62, 113, 34
DRAWING_W = 560
# Cards that share a row of the sheet share a height.
HEIGHTS = dict(zip(LAYOUTS, (136, 136, 104, 104, 136, 136, 218, 218, 196), strict=True))


def graph_svg(slug: str) -> str:
    compiled = ARCHITECTURES[slug].graph.get_graph()
    layout = LAYOUTS[slug]
    nodes = {n for n in compiled.nodes if not n.startswith("__")}
    if nodes != layout.keys():
        raise SystemExit(f"The drawing of {slug} does not match its graph: {nodes ^ layout.keys()}")
    edges = [
        (e.source, e.target, e.conditional) for e in compiled.edges if not (e.source + e.target).count("__")
    ]

    columns = max(c for c, _, _ in layout.values())
    rows = max(r for _, r, _ in layout.values())
    left = (DRAWING_W - columns * CELL_W - BOX_W) / 2
    height = HEIGHTS[slug]
    top = (height - rows * CELL_H - BOX_H) / 2 - (8 if slug == "self" else 0)
    box = {n: (left + c * CELL_W, top + r * CELL_H) for n, (c, r, _) in layout.items()}
    parts = [path(slug, box, *edge) for edge in edges]
    for name, (x, y) in box.items():
        fill, border = ROLES[layout[name][2]]
        ink = "#fff" if layout[name][2] == "answer" else INK
        label = NAMES.get(name, name.replace("_", " ").capitalize())
        if name in PARALLEL:  # one box per parallel branch, hinted at by a stack
            for offset in (8, 4):
                parts.append(
                    f'<rect x="{x + offset}" y="{y - offset}" width="{BOX_W}" height="{BOX_H}" rx="8" fill="{fill}" stroke="{border}"/>'
                )
            parts.append(
                f'<text x="{x + BOX_W / 2}" y="{y + BOX_H + 18}" font-size="12.5" fill="{MUTED}" text-anchor="middle">{PARALLEL[name]}</text>'
            )
        parts.append(
            f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="8" fill="{fill}" stroke="{border}" stroke-width="1.4"/>'
        )
        parts.append(
            f'<text x="{x + BOX_W / 2}" y="{y + 22}" font-size="14" font-weight="550" fill="{ink}" text-anchor="middle">{label}</text>'
        )
    return f'<svg width="{DRAWING_W}" height="{height}">{"".join(parts)}</svg>'


def path(slug: str, box: dict, source: str, target: str, conditional: bool) -> str:
    (x1, y1), (x2, y2) = box[source], box[target]
    middle, gap = BOX_H / 2, 6
    loops = {
        ("agentic", "decide", "search"),
        ("corrective", "grade", "correct"),
        ("self", "generate", "critique"),
    }
    in_loop = (slug, source, target) in loops or (slug, target, source) in loops
    if (source, target) == ("critique", "rewrite"):  # below the box in between
        a, b, y = x1 + BOX_W / 2, x2 + BOX_W / 2, y1 + BOX_H
        d = f"M{a},{y} C{a},{y + 30} {b},{y + 30} {b},{y + gap}"
    elif (source, target) == ("filter_relevant", "rewrite"):
        d = f"M{x1 + 24},{y1 + BOX_H} C{x1 + 18},{y1 + BOX_H + 20} {x2 + BOX_W - 18},{y2 - 24} {x2 + BOX_W - 24},{y2 - gap}"
    elif slug == "advanced" and y1 != y2:  # the line break of a long chain
        turn = (y1 + BOX_H + y2) / 2
        d = f"M{x1 + BOX_W / 2},{y1 + BOX_H} L{x1 + BOX_W / 2},{turn} L{x2 + BOX_W / 2},{turn} L{x2 + BOX_W / 2},{y2 - gap}"
    elif y1 == y2:
        shift = (-7 if x2 > x1 else 7) if in_loop else 0
        start, end = (x1 + BOX_W, x2 - gap) if x2 > x1 else (x1, x2 + BOX_W + gap)
        d = f"M{start},{y1 + middle + shift} L{end},{y2 + middle + shift}"
    elif x1 == x2:
        x = x1 + BOX_W / 2 + ((-14 if y2 > y1 else 14) if in_loop else 0)
        d = f"M{x},{y1 + BOX_H} L{x},{y2 - gap}" if y2 > y1 else f"M{x},{y1} L{x},{y2 + BOX_H + gap}"
    else:  # to the right, on another row
        bend = (x2 - x1 - BOX_W) / 2
        d = f"M{x1 + BOX_W},{y1 + middle} C{x1 + BOX_W + bend},{y1 + middle} {x2 - bend - 4},{y2 + middle} {x2 - gap},{y2 + middle}"
    dash = ' stroke-dasharray="5 4"' if conditional else ""
    return f'<path d="{d}" fill="none" stroke="#7d8894" stroke-width="1.6"{dash} marker-end="url(#arrow)"/>'


def architectures() -> None:
    cards = "".join(
        f'<div class="card arch"><div class="title"><b>{n}</b>{a.name}</div><div class="best">{a.best_for}</div>{graph_svg(a.slug)}</div>'
        for n, a in enumerate(ARCHITECTURES.values(), start=1)
    )
    explained = {
        "decide": ("Decides or judges", "chooses a source, grades evidence, checks a draft"),
        "retrieve": ("Retrieves", "vectors, keywords, SQL, graph, media"),
        "prepare": ("Prepares evidence", "fuses, reranks, compresses"),
        "answer": ("Answers", "writes with citations, or declines"),
    }
    legend = "".join(
        f'<div class="key"><i style="background:{ROLES[r][0]};border-color:{ROLES[r][1]}"></i><div><b>{t}</b><br>{d}</div></div>'
        for r, (t, d) in explained.items()
    )
    line = '<svg width="34" height="14"><path d="M0,7 L34,7" stroke="#7d8894" stroke-width="2" stroke-dasharray="5 4"/></svg>'
    legend += (
        f'<div class="key">{line}<div>A dashed line is taken only when a decision calls for it</div></div>'
    )
    marker = '<svg width="0" height="0" style="position:absolute"><defs><marker id="arrow" viewBox="0 0 8 8" refX="5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0.6 L7,4 L0,7.4 z" fill="#7d8894"/></marker></defs></svg>'
    render(
        "architectures",
        f'{marker}<div class="page"><h1>Nine architectures, nine LangGraph graphs</h1><div class="grid">{cards}<div class="arch legend">{legend}</div></div></div>',
        """
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 22px; }
        .arch { padding: 18px 0 8px; }
        .title { font-size: 20px; font-weight: 650; padding: 0 22px; } .title b { color: #257de0; margin-right: 10px; }
        .best { font-size: 15.5px; color: #5c6670; padding: 2px 22px 0; }
        .arch svg { display: block; }
        .legend { padding: 18px 26px; display: grid; align-content: center; gap: 13px; font-size: 15px; color: #5c6670; line-height: 1.35; }
        .legend b { color: #191919; } .key { display: flex; gap: 14px; align-items: center; }
        .key i { width: 34px; height: 22px; border: 1.5px solid; border-radius: 6px; flex: none; } .key svg { flex: none; }
        """,
    )


# --- Benchmark --------------------------------------------------------------------------------------


def benchmark() -> None:
    results = json.loads((ROOT / "docs" / "results" / "benchmark.json").read_text())
    kinds, rows = results["kinds"], sorted(results["architectures"].values(), key=lambda r: -r["total"])
    head = "".join(f"<th>{kind}</th>" for kind in kinds)
    body = ""
    for row in rows:
        cells = "".join(
            f'<td style="background:{BLUES[row["solved"][k]]};color:{"#fff" if row["solved"][k] >= 4 else INK}">{row["solved"][k]}</td>'
            for k in kinds
        )
        body += f'<tr><th class="name">{row["name"]}</th>{cells}<td class="total">{row["total"]}<small> / 48</small></td></tr>'
    scale = "".join(f'<i style="background:{color}"></i>' for color in BLUES)
    render(
        "benchmark",
        f"""<div class="page"><h1>Which architecture solves which kind of question?</h1>
        <div class="sub">Questions solved out of 6 of each kind, on 48 questions that were not used during development.<br>
        Measured with the offline reasoner, so differences come from the architecture and not from a language model.</div>
        <table><tr><th></th>{head}<th>Total</th></tr>{body}</table>
        <div class="scale">0 solved {scale} 6 solved</div></div>""",
        """
        table { border-spacing: 3px; margin: 24px 0 14px -3px; width: 100%; table-layout: fixed; }
        th { font-size: 15.5px; font-weight: 550; color: #5c6670; padding: 0 6px 8px; vertical-align: bottom; line-height: 1.25; }
        tr > th:first-child { width: 168px; }
        .name { text-align: left; color: #191919; font-size: 18px; font-weight: 600; vertical-align: middle; padding: 0; }
        td { height: 46px; text-align: center; font-size: 19px; font-weight: 600; border-radius: 5px; }
        .total { background: none; font-size: 22px; font-weight: 700; } small { font-size: 14px; color: #5c6670; font-weight: 500; }
        .scale { display: flex; gap: 3px; align-items: center; font-size: 15px; color: #5c6670; } .scale i { width: 30px; height: 14px; border-radius: 3px; }
        .scale i:first-of-type { margin-left: 8px; } .scale i:last-of-type { margin-right: 8px; }
        """,
    )


# --- A real run ---------------------------------------------------------------------------------------


def trace() -> None:
    question = "Which supplier had the most late deliveries in 2025, and what penalty does its contract set?"
    run = answer_question("agentic", question, record=False)
    steps = "".join(
        f'<div class="line"><span class="step">{s["step"]}</span><span>{html.escape(s["summary"])}</span></div>'
        for s in run.trace
    )
    sources = "".join(
        f'<div class="source">[{c["number"]}] {c["title"]} <em>{html.escape(c["section"])}</em></div>'
        for c in run.citations
    )
    render(
        "trace",
        f"""<div class="terminal"><div class="bar"><i></i><i></i><i></i></div>
        <div class="command"><b>$</b> python manage.py ask agentic "{question}"</div>
        {steps}<div class="answer">{html.escape(run.answer)}</div>{sources}<div class="foot">{run.duration_ms} ms, reasoner: {run.reasoner}</div></div>""",
        """
        .terminal { width: 1200px; background: #131a22; border-radius: 16px; padding: 22px 30px 26px; color: #d7dee6;
                    font: 17px/1.62 ui-monospace, "SF Mono", Menlo, monospace; }
        .bar { display: flex; gap: 8px; margin-bottom: 18px; } .bar i { width: 13px; height: 13px; border-radius: 50%; background: #3a4653; }
        .command { color: #fff; margin-bottom: 14px; } .command b { color: #6aabf1; }
        .line { display: flex; } .step { width: 122px; flex: none; color: #6aabf1; }
        .answer { color: #6fe0b9; margin: 16px 0 12px; } .source { color: #aab6c2; } .source em { color: #74818e; font-style: normal; }
        .foot { color: #74818e; margin-top: 12px; }
        """,
    )


# --- Formats --------------------------------------------------------------------------------------------


def formats() -> None:
    import av
    import pdfplumber

    media = ROOT / "sample_data" / "media"

    def figure(name: str, index: int = 0) -> Image.Image:
        with pdfplumber.open(media / name) as pdf:
            page = pdf.pages[0]
            found = page.images[index]
            return (
                page.crop((found["x0"], found["top"], found["x1"], found["bottom"]))
                .to_image(resolution=220)
                .original
            )

    def frame(name: str, second: float) -> Image.Image:
        with av.open(str(media / name)) as container:
            return next(f.to_image() for f in container.decode(video=0) if f.time >= second)

    scan = figure("scanned_delivery_note.pdf")
    waveform = (
        '<div class="wave">'
        + "".join(
            f'<i style="height:{h}px"></i>'
            for h in (
                18,
                40,
                62,
                34,
                78,
                96,
                52,
                70,
                110,
                84,
                46,
                66,
                98,
                58,
                30,
                74,
                104,
                62,
                38,
                88,
                54,
                24,
                60,
                92,
                44,
                20,
            )
        )
        + "</div>"
    )
    panels = [
        ("Chart in a PDF", image_tag(figure("investor_report_q4_2025.pdf")), "What was the revenue in Q3 according to the bar chart?"),
        ("Scanned page", image_tag(scan.crop((0, 0, scan.width, int(scan.height * 0.44)))), "How many units were damaged on arrival according to the scanned delivery note?"),
        ("Diagram in a PDF", image_tag(figure("hx350_service_manual.pdf")), "Which parts does the cooling loop diagram show?"),
        ("Table in a PDF", None, "What does the table say about revenue in Asia Pacific?"),
        ("Audio recording", waveform, "Which dividend was proposed on the earnings call?"),
        ("Training video", image_tag(frame("lockout_training.mp4", 15.5)), "Which emergency number is shown on screen in the training video?"),
    ]  # fmt: skip
    cards = ""
    for title, picture, question in panels:
        run = answer_question("multimodal", question, record=False)
        if picture is None:
            with pdfplumber.open(media / "investor_report_q4_2025.pdf") as pdf:
                left, top, right, bottom = pdf.pages[0].find_tables()[0].bbox
                picture = image_tag(
                    pdf.pages[0]
                    .crop((left - 1, top - 1, right + 1, bottom + 1))
                    .to_image(resolution=220)
                    .original
                )
        cited = run.citations[0]
        place = (
            f"page {cited['page']}"
            if "page" in cited
            else f"at {cited['section']}"
            if "start" in cited
            else ""
        )
        cards += f"""<div class="card panel"><div class="picture">{picture}</div><div class="kind">{title}</div>
            <div class="question">{html.escape(question)}</div><div class="reply">{html.escape(shorten(run.answer))}</div>
            <div class="cite">{cited["title"]}{", " + place if place else ""}</div></div>"""
    render(
        "formats",
        f'<div class="page"><h1>One question answering system for every format</h1><div class="panels">{cards}</div></div>',
        """
        .panels { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 22px; }
        .panel { padding: 14px 16px 16px; display: flex; flex-direction: column; }
        .picture { height: 186px; display: flex; align-items: center; justify-content: center; background: #f6f8fa; border-radius: 8px; overflow: hidden; }
        .picture img { max-width: 100%; max-height: 100%; }
        .kind { font-size: 14.5px; font-weight: 650; color: #257de0; margin-top: 13px; }
        .question { font-size: 17px; font-weight: 600; line-height: 1.35; margin-top: 3px; }
        .reply { font-size: 16px; line-height: 1.42; margin-top: 8px; flex: 1; }
        .cite { font-size: 13.5px; color: #5c6670; margin-top: 10px; }
        .wave { display: flex; gap: 5px; align-items: center; } .wave i { width: 5px; border-radius: 3px; background: #519ced; }
        """,
    )


def shorten(answer: str, limit: int = 165) -> str:
    text = answer.replace(" [1]", "")
    return text if len(text) <= limit else text[: text.rfind(" ", 0, limit)] + " ..."


def image_tag(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


# --- System overview ------------------------------------------------------------------------------------


def overview() -> None:
    chips = lambda *names: "".join(f"<span>{n}</span>" for n in names)  # noqa: E731
    render(
        "overview",
        f"""<div class="page">
        <div class="flow">
          <div class="column">
            <div class="card box"><h2>Files</h2><div class="chips">{chips("PDF", "Markdown", "CSV", "Images", "Scans", "Audio", "Video")}</div></div>
            <div class="arrow down"></div>
            <div class="card box"><h2>Ingestion</h2><p>Reads text, tables and figures. Recognises text in pictures, transcribes speech, splits, embeds and extracts relationships.</p></div>
          </div>
          <div class="arrow right"></div>
          <div class="column">
            <div class="card box fill"><h2>Knowledge</h2>
              <div class="store"><b>Vector index</b>Chroma, BGE embeddings</div>
              <div class="store"><b>Keyword index</b>BM25, exact references</div>
              <div class="store"><b>Knowledge graph</b>Entities and relationships</div>
              <div class="store"><b>Business database</b>Read-only, checked SQL</div>
            </div>
          </div>
          <div class="arrow both"></div>
          <div class="column wide">
            <div class="card box dark"><h2>Nine LangGraph graphs</h2><div class="chips">{chips(*(a.name.replace(" RAG", "").replace("Self-RAG", "Self-RAG") for a in ARCHITECTURES.values()))}</div></div>
            <div class="arrow updown"></div>
            <div class="card box"><h2>Reasoner</h2><p>One interface for every decision: rewrite, route, grade, answer, critique.</p>
              <div class="split"><div><b>Offline</b>Small ONNX models and rules. No key.</div><div><b>LLM</b>Claude or any LangChain model.</div></div></div>
          </div>
          <div class="arrow both"></div>
          <div class="column">
            <div class="card box"><h2>django-bolt API</h2><p>Query, stream steps live, compare architectures, upload documents, explore the graph.</p></div>
            <div class="arrow down"></div>
            <div class="card box accent"><h2>Answer</h2><p>With citations down to page and timestamp, and a trace of every step. Or an honest "not found".</p></div>
          </div>
        </div></div>""",
        """
        .page { padding: 30px 28px; }
        .flow { display: flex; align-items: stretch; } .column { display: flex; flex-direction: column; flex: 1 1 0; } .column.wide { flex-grow: 1.3; }
        .box { padding: 17px 18px; flex: 1; } .fill { display: flex; flex-direction: column; gap: 9px; }
        h2 { font-size: 19px; margin-bottom: 8px; } p { font-size: 15.5px; line-height: 1.45; color: #46505a; }
        .chips { display: flex; flex-wrap: wrap; gap: 6px; } .chips span { font-size: 14.5px; padding: 4px 10px; border-radius: 20px; background: #eaf3fe; }
        .dark { background: #22303f; border-color: #22303f; color: #fff; } .dark .chips span { background: #3b4d61; }
        .store { font-size: 14.5px; color: #46505a; border-left: 3px solid #00b894; padding: 3px 0 3px 11px; line-height: 1.4; flex: 1; align-content: center; } .store b { display: block; color: #191919; font-size: 15.5px; }
        .split { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 11px; font-size: 14.5px; line-height: 1.4; color: #46505a; }
        .split div { background: #f6f8fa; border-radius: 8px; padding: 9px 11px; } .split b { display: block; color: #191919; }
        .accent { border-color: #257de0; background: #f3f8ff; }
        .arrow { position: relative; flex: none; } .arrow.right, .arrow.both { width: 38px; } .arrow.down, .arrow.updown { height: 34px; }
        .arrow::before { content: ""; position: absolute; background: #7d8894; }
        .right::before, .both::before { height: 2px; left: 6px; right: 6px; top: 50%; } .down::before, .updown::before { width: 2px; top: 5px; bottom: 5px; left: 50%; }
        .arrow::after { content: ""; position: absolute; border: 6px solid transparent; }
        .right::after, .both::after { border-left-color: #7d8894; right: 0; top: calc(50% - 5px); }
        .down::after, .updown::after { border-top-color: #7d8894; bottom: 0; left: calc(50% - 5px); }
        """,
    )


# --- API documentation ------------------------------------------------------------------------------------


def api_docs() -> None:
    """Start the real server and photograph its documentation page."""
    port = "8137"
    server = subprocess.Popen(
        [sys.executable, "manage.py", "runbolt", "--host", "127.0.0.1", "--port", port],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        for _ in range(60):
            try:
                urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1).close()
                break
            except OSError:
                time.sleep(0.5)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "page.png"
            capture(f"http://127.0.0.1:{port}/docs", target, 1200, 1150, folder, "--virtual-time-budget=9000")
            with Image.open(target) as image:
                image.convert("RGB").quantize(128).save(OUT / "api_docs.png", optimize=True)
                print(f"api_docs.png {image.width}x{image.height}")
    finally:
        server.terminate()
        server.wait(timeout=20)


# --- docs/architectures.md --------------------------------------------------------------------------------


def handbook() -> None:
    """One section per architecture: its own docstring, its graph and a real run of its first use case."""
    parts = [
        "# The nine architectures\n",
        "Each section shows the graph as LangGraph compiled it and a real run on the sample documents with the "
        "offline reasoner.\n\n"
        "*Generated by `scripts/render_images.py handbook`. Edit the docstrings in "
        "[`apps/rag/architectures`](../apps/rag/architectures) instead of this file.*\n",
    ]
    for number, a in enumerate(ARCHITECTURES.values(), start=1):
        module = sys.modules[
            f"apps.rag.architectures.{ {'graph': 'graph_rag', 'self': 'self_rag'}.get(a.slug, a.slug) }"
        ]
        explanation = " ".join(module.__doc__.split()).split(": ", 1)[1].replace("``", "`")
        label = lambda n: NAMES.get(n, n.replace("_", " ").capitalize())  # noqa: E731
        edges = [e for e in a.graph.get_graph().edges if not (e.source + e.target).count("__")]
        lines = [
            f"    {e.source}[{label(e.source)}] {'-.->' if e.conditional else '-->'} {e.target}[{label(e.target)}]"
            for e in edges
        ]
        check = next(case for case in USE_CASES if case.architecture == a.slug).checks[0]
        if a.slug == "agentic":
            check = next(c for case in USE_CASES if case.name == "Investigative system" for c in case.checks)
        run = answer_question(a.slug, check.question, record=False)
        steps = "\n".join(f"| `{s['step']}` | {s['summary'].replace('|', '&#124;')} |" for s in run.trace)
        sources = "\n".join(
            f"{c['number']}. {c['title']}{', ' + c['section'] if c['section'] else ''}{f', page {c["page"]}' if 'page' in c else ''}"
            for c in run.citations
        )
        example = (
            f"> **{check.question}**\n>\n> {run.answer}\n\n{sources}\n\n"
            f"<details><summary>Steps of this run</summary>\n\n| Step | What happened |\n|---|---|\n{steps}\n\n</details>\n"
        )
        if a.slug == "adaptive":  # one question for each route
            runs = [
                answer_question(a.slug, c.question, record=False)
                for c in USE_CASES_BY_NAME["Enterprise AI platform"].checks
            ]
            rows = "\n".join(f"| {r.question} | `{r.route}` | {r.answer} |" for r in runs)
            example = f"| Question | Route | Answer |\n|---|---|---|\n{rows}\n"
        parts.append(
            f"## {number}. {a.name}\n\n**Best for:** {a.best_for}\n\n{explanation[0].upper()}{explanation[1:]}\n\n"
            "```mermaid\nflowchart LR\n" + "\n".join(lines) + "\n```\n\n"
            f"**Tested use cases:** {', '.join(a.use_cases)}\n\n{example}"
        )
    (ROOT / "docs" / "architectures.md").write_text("\n".join(parts), encoding="utf-8")
    print("architectures.md")


IMAGES = {f.__name__: f for f in (overview, architectures, benchmark, trace, formats, api_docs, handbook)}

if __name__ == "__main__":
    for name in sys.argv[1:] or IMAGES:
        IMAGES[name]()
