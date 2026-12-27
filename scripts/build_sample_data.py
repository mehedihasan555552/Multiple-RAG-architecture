"""Regenerates the sample media and business data. The results are committed, so this is rarely needed.

    uv run --group assets python scripts/build_sample_data.py

The recordings are narrated by the macOS `say` command and encoded with ffmpeg.
"""

import csv
import io
import random
import subprocess
import tempfile
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent / "sample_data"
MEDIA = ROOT / "media"
ANALYTICS = ROOT / "analytics"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

INK, BLUE, PALE = "#1f2933", "#2f6fb0", "#e8f0f8"


# --- Pictures -----------------------------------------------------------------------------------


def bar_chart(labels, values, title, unit) -> bytes:
    figure, axes = plt.subplots(figsize=(7, 4), dpi=200)
    bars = axes.bar(labels, values, color=BLUE, width=0.55)
    axes.bar_label(bars, padding=4, fontsize=13, color=INK)
    axes.set_title(title, fontsize=14, color=INK, pad=14)
    axes.set_ylabel(unit, fontsize=11, color=INK)
    axes.set_ylim(0, max(values) * 1.18)
    axes.tick_params(labelsize=12, colors=INK)
    axes.spines[["top", "right"]].set_visible(False)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


def flow_diagram(title, boxes) -> Image.Image:
    width, height = 420 * len(boxes) + 80, 420
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((width / 2, 60), title, font=ImageFont.truetype(BOLD, 38), fill=INK, anchor="mm")
    label = ImageFont.truetype(FONT, 34)
    for i, text in enumerate(boxes):
        left = 60 + i * 420
        draw.rounded_rectangle((left, 170, left + 300, 310), 18, fill=PALE, outline=BLUE, width=5)
        draw.text((left + 150, 240), text, font=label, fill=INK, anchor="mm")
        if i < len(boxes) - 1:
            draw.line((left + 306, 240, left + 408, 240), fill=INK, width=6)
            draw.polygon([(left + 418, 240), (left + 392, 226), (left + 392, 254)], fill=INK)
    return image


def scanned_note() -> Image.Image:
    lines = [
        ("DELIVERY NOTE DN-20417", BOLD, 58),
        ("Supplier: Brightwater Castings", FONT, 42),
        ("Date received: 18 June 2025", FONT, 42),
        ("Item: BC-12 pump housing", FONT, 42),
        ("Quantity delivered: 140 units", FONT, 42),
        ("Damaged on arrival: 3 units", FONT, 42),
        ("Received by: Lucas Okafor", FONT, 42),
        ("Stored in: Warehouse 4, row C", FONT, 42),
    ]
    page = Image.new("L", (1654, 2339), 250)
    draw = ImageDraw.Draw(page)
    y = 260
    for text, font, size in lines:
        draw.text((200, y), text, font=ImageFont.truetype(font, size), fill=40)
        y += size * 2.1
    # A slight tilt, blur and speckle, as from a real scanner.
    page = page.rotate(0.6, fillcolor=250, resample=Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(0.8)
    )
    noise, pixels = random.Random(7), page.load()
    for _ in range(9000):
        pixels[noise.randrange(page.width), noise.randrange(page.height)] = noise.randrange(120, 230)
    return page


# --- PDFs ---------------------------------------------------------------------------------------

TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=26, spaceAfter=10)
HEADING = ParagraphStyle(
    "heading", fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=12, spaceAfter=4
)
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15, spaceAfter=6)


def pdf(name: str, title: str, blocks: list) -> None:
    story = [Paragraph(title, TITLE)]
    for block in blocks:
        match block:
            case ("h", text):
                story.append(Paragraph(text, HEADING))
            case ("table", caption, rows):
                table = Table(rows, hAlign="LEFT", colWidths=[5.2 * cm] * len(rows[0]))
                table.setStyle(
                    TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.6, colors.grey),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PALE)),
                            ("FONTSIZE", (0, 0), (-1, -1), 10),
                        ]
                    )
                )
                story += [Paragraph(caption, BODY), table, Spacer(1, 10)]
            case ("figure", caption, data):
                with Image.open(io.BytesIO(data)) as image:
                    height = 15 * cm * image.height / image.width
                story += [PdfImage(io.BytesIO(data), 15 * cm, height), Paragraph(caption, BODY)]
            case text:
                story.append(Paragraph(text, BODY))
    # Fixed metadata keeps the files identical between runs.
    SimpleDocTemplate(str(MEDIA / name), pagesize=A4, title=title, invariant=1).build(story)


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def build_pdfs() -> None:
    pdf(
        "hx200_user_guide.pdf",
        "HX-200 Pump User Guide",
        [
            ("h", "Installation"),
            "Place the HX-200 on a level surface. Tighten the four housing bolts to 12 newton metres in a cross "
            "pattern. Fill the pump with water before the first start.",
            ("h", "Factory reset"),
            "To reset the controller, hold the power button for ten seconds until the status light turns amber. "
            "A reset deletes the network settings but keeps the operating hours.",
            ("h", "Error codes"),
            "Error E-17 means that the pump is running dry. Error E-22 means that the motor is too hot. "
            "Error E-31 means that the controller has lost its network connection.",
            ("h", "Maintenance"),
            "Replace the shaft seal every 4,000 operating hours. Clean the intake filter once a month.",
            ("h", "Warranty"),
            "The HX-200 has a warranty of 24 months from the date of delivery. Running the pump dry voids the warranty.",
        ],
    )
    pdf(
        "investor_report_q4_2025.pdf",
        "Halcyon Industries Investor Report Q4 2025",
        [
            ("h", "Highlights"),
            "Halcyon Industries closed the year with record revenue in every quarter. Free cash flow reached 83 million "
            "dollars. The net debt ratio fell to 0.9.",
            (
                "table",
                "Table 1. Revenue by region in 2025",
                [
                    ["Region", "Revenue in million dollars", "Growth"],
                    ["Europe", "318", "14 percent"],
                    ["North America", "241", "19 percent"],
                    ["Asia Pacific", "139", "24 percent"],
                    ["Rest of World", "52", "9 percent"],
                ],
            ),
            (
                "figure",
                "Figure 1. Bar chart of revenue by quarter in 2025",
                bar_chart(
                    ["Q1", "Q2", "Q3", "Q4"],
                    [173, 183, 193, 201],
                    "Revenue by quarter in 2025",
                    "Million dollars",
                ),
            ),
        ],
    )
    pdf(
        "acoustic_leak_detection_paper.pdf",
        "Acoustic Leak Detection in Industrial Pumps",
        [
            ("h", "Abstract"),
            "We compare an acoustic microphone array with two established methods for finding leaks in industrial pumps. "
            "The acoustic array found leaks earlier and with higher accuracy than pressure sensors.",
            ("h", "Method"),
            "We recorded 1,280 hours of sound from 22 pumps and added 340 artificial leaks of known size.",
            (
                "table",
                "Table 1. Detection results by method",
                [
                    ["Method", "Accuracy", "Median detection time"],
                    ["Acoustic array", "96.1 percent", "4 minutes"],
                    ["Pressure sensor", "88.4 percent", "19 minutes"],
                    ["Visual inspection", "71.0 percent", "26 hours"],
                ],
            ),
            (
                "figure",
                "Figure 1. Bar chart of acoustic detection accuracy by noise level",
                bar_chart(["Quiet", "Normal", "Loud"], [97, 94, 81], "Accuracy by noise level", "Percent"),
            ),
            ("h", "Conclusion"),
            "Acoustic detection is practical in quiet and normal environments. In loud halls it should be combined "
            "with pressure sensors.",
        ],
    )
    pdf(
        "hx350_service_manual.pdf",
        "HX-350 Pump Service Manual",
        [
            ("h", "Cooling loop"),
            "The HX-350 cools its motor with a closed water loop. Drain the loop before you replace any of its parts.",
            (
                "figure",
                "Figure 1. Diagram of the cooling loop",
                png_bytes(
                    flow_diagram(
                        "HX-350 cooling loop",
                        ["Intake filter", "Booster pump", "Heat exchanger", "Return valve"],
                    )
                ),
            ),
            (
                "table",
                "Table 1. Torque settings",
                [
                    ["Fastener", "Torque", "Tool"],
                    ["Housing bolts", "18 newton metres", "13 mm socket"],
                    ["Motor bracket", "25 newton metres", "17 mm socket"],
                    ["Sensor mount", "4 newton metres", "Hex key 4"],
                ],
            ),
            ("h", "Drain procedure"),
            "Close the inlet, open the drain plug and wait until the gauge shows zero. The loop holds 6.5 litres.",
        ],
    )
    scanned_note().save(MEDIA / "scanned_delivery_note.pdf", resolution=200)


# --- Recordings ---------------------------------------------------------------------------------

CALL = (
    "Welcome to the third quarter 2025 earnings call. Revenue rose to 193 million dollars. "
    "Order intake reached 212 million dollars, the highest value so far. "
    "We plan capital spending of 45 million dollars next year, mainly for the Rotterdam plant. "
    "The board proposes a dividend of 60 cents per share."
)
SLIDES = [
    ("Safe pump service", "Lockout training", "This training shows how to service a pump safely."),
    (
        "Step 1",
        "Lock the main switch",
        "First, switch off the pump and lock the main switch with your own padlock.",
    ),
    ("Step 2", "Wait 5 minutes", "Then wait five minutes, so that the pressure in the housing can drop."),
    (
        "Step 3",
        "Emergency number 5550",
        "Check that the pressure gauge shows zero before you open the housing.",
    ),
]


def run(*command) -> None:
    subprocess.run([str(part) for part in command], check=True, capture_output=True)


def build_recordings() -> None:
    encode = ["ffmpeg", "-y", "-loglevel", "error"]
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        run("say", "-v", "Daniel", "-r", "165", "-o", tmp / "call.aiff", CALL)
        run(
            *encode,
            "-i",
            tmp / "call.aiff",
            "-ac",
            1,
            "-ar",
            22050,
            "-b:a",
            "40k",
            MEDIA / "earnings_call_q3_2025.mp3",
        )
        parts = []
        for i, (heading, text, speech) in enumerate(SLIDES):
            slide = Image.new("RGB", (1280, 720), ["#12324f", "#1d4d3a", "#5a3413", "#4a1f3d"][i])
            draw = ImageDraw.Draw(slide)
            draw.text((640, 290), heading, font=ImageFont.truetype(BOLD, 84), fill="white", anchor="mm")
            draw.text((640, 420), text, font=ImageFont.truetype(FONT, 60), fill="white", anchor="mm")
            slide.save(tmp / f"{i}.png")
            run("say", "-v", "Daniel", "-r", "165", "-o", tmp / f"{i}.aiff", f"{speech} [[slnc 700]]")
            run(
                *encode,
                "-loop",
                1,
                "-i",
                tmp / f"{i}.png",
                "-i",
                tmp / f"{i}.aiff",
                "-shortest",
                "-r",
                10,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                30,
                "-c:a",
                "aac",
                "-b:a",
                "48k",
                "-ac",
                1,
                tmp / f"{i}.mp4",
            )
            parts.append(f"file '{tmp / f'{i}.mp4'}'")
        (tmp / "parts.txt").write_text("\n".join(parts))
        run(
            *encode,
            "-f",
            "concat",
            "-safe",
            0,
            "-i",
            tmp / "parts.txt",
            "-c",
            "copy",
            MEDIA / "lockout_training.mp4",
        )


# --- Tables -------------------------------------------------------------------------------------


def write_csv(path: Path, header: list[str], rows: list) -> None:
    with path.open("w", newline="") as file:
        csv.writer(file).writerows([header, *rows])


def build_tables() -> None:
    write_csv(
        MEDIA / "spare_parts_price_list.csv",
        ["Part", "Description", "Price in dollars", "Lead time in days"],
        [
            ["SK-5", "Seal kit for HX-500", "84", "2"],
            ["MC-7", "Controller for HX-200 and HX-350", "412", "21"],
            ["TS-4", "Temperature sensor for HX-350", "57", "5"],
            ["D-90", "Electric motor for HX-350", "1,190", "35"],
            ["BC-12", "Pump housing for HX-200", "268", "28"],
        ],
    )
    write_csv(
        ANALYTICS / "suppliers.csv",
        ["name", "country", "category"],
        [
            ["Nordwind Components", "Norway", "Electronics"],
            ["Castellan Drives", "Italy", "Motors"],
            ["Brightwater Castings", "United Kingdom", "Castings"],
            ["Orlo Seals", "Japan", "Seals"],
        ],
    )
    revenue = {
        ("Pumps", 2024): [118, 124, 129, 133],
        ("Services", 2024): [31, 33, 35, 37],
        ("Pumps", 2025): [131, 138, 144, 149],
        ("Services", 2025): [42, 45, 49, 52],
    }
    write_csv(
        ANALYTICS / "quarterly_results.csv",
        ["segment", "period_start", "year", "quarter", "revenue_musd"],
        [
            [segment, date(year, 3 * q - 2, 1), year, q, values[q - 1]]
            for (segment, year), values in revenue.items()
            for q in range(1, 5)
        ],
    )
    items = {
        "Nordwind Components": ("MC-7 controller", 390),
        "Castellan Drives": ("D-90 motor", 1100),
        "Brightwater Castings": ("BC-12 housing", 250),
        "Orlo Seals": ("SK-5 seal", 75),
    }
    late = {
        2024: {"Nordwind Components": 2, "Castellan Drives": 5, "Brightwater Castings": 1, "Orlo Seals": 0},
        2025: {"Nordwind Components": 7, "Castellan Drives": 3, "Brightwater Castings": 2, "Orlo Seals": 0},
    }
    rng, orders = random.Random(2025), []
    for year, counts in late.items():
        for supplier, (item, price) in items.items():
            for n in range(12):
                ordered = date(year, 1, 5) + timedelta(days=28 * n)
                due = ordered + timedelta(days=18)
                delay = rng.randint(3, 20) if n < counts[supplier] else -rng.randint(0, 4)
                quantity = rng.randrange(20, 120, 10)
                orders.append(
                    [supplier, item, quantity, quantity * price, ordered, due, due + timedelta(days=delay)]
                )
    header = ["supplier", "item", "quantity", "amount_usd", "ordered_on", "due_on", "delivered_on"]
    write_csv(
        ANALYTICS / "purchase_orders.csv", header, sorted(orders, key=lambda order: (order[4], order[0]))
    )
    tickets = []
    for category, count in {
        "Late delivery": 14,
        "Leaking seal": 9,
        "Controller fault": 6,
        "Invoice question": 4,
    }.items():
        for n in range(count):
            opened = date(2025, 1, 8) + timedelta(days=24 * n + len(category))
            product = ["HX-200", "HX-350", "HX-500"][n % 3]
            tickets.append([product, category, opened, opened + timedelta(days=rng.randint(1, 9))])
    write_csv(
        ANALYTICS / "support_tickets.csv",
        ["product", "category", "opened_on", "resolved_on"],
        sorted(tickets, key=lambda t: t[2]),
    )


if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    ANALYTICS.mkdir(parents=True, exist_ok=True)
    build_tables()
    build_pdfs()
    (MEDIA / "energy_use_chart.png").write_bytes(
        bar_chart(["HX-200", "HX-350", "HX-500"], [4.1, 6.8, 9.4], "Energy use by pump model", "Kilowatts")
    )
    flow_diagram(
        "Payment platform architecture", ["Web Shop", "Payment Gateway", "Ledger Service", "Settlement Queue"]
    ).save(MEDIA / "payment_platform_diagram.png")
    build_recordings()
