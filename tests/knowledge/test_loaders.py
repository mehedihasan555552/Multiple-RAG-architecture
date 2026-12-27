"""What each format turns into. Expected values were read from the files by eye, not from the output."""

import pytest
from django.conf import settings

from apps.core.errors import UnreadableDocumentError, UnsupportedDocumentError
from apps.knowledge.loaders import load_file

SAMPLES = settings.BASE_DIR / "sample_data"


@pytest.fixture
def load(reasoner, tmp_path, settings):
    settings.MEDIA_ROOT = tmp_path

    def run(name, title="Sample"):
        return load_file(SAMPLES / name, title, reasoner)

    return run


def only(passages, modality):
    [passage] = [p for p in passages if p.metadata["modality"] == modality]
    return passage


def test_markdown_keeps_its_headings(load):
    sections = {p.metadata["section"]: p.page_content for p in load("documents/employee_handbook.md")}
    assert sections["Annual leave"].startswith("Employees accrue 24 days")


def test_markdown_tables_become_readable_rows(tmp_path, reasoner):
    file = tmp_path / "plans.md"
    file.write_text(
        "# Plans\n\n## Prices\nPick a plan.\n\n| Plan | Price |\n|---|---|\n| Basic | 9 |\n| Team | 29 |\n"
    )
    table = only(load_file(file, "Plans", reasoner), "table")
    assert table.page_content == "Plan: Basic; Price: 9.\nPlan: Team; Price: 29."


def test_csv_rows_name_their_columns(load):
    assert (
        "Part: MC-7; Description: Controller for HX-200 and HX-350; Price in dollars: 412"
        in load("media/spare_parts_price_list.csv")[0].page_content
    )


def test_pdf_text_is_split_by_heading(load):
    sections = {p.metadata["section"]: p for p in load("media/hx200_user_guide.pdf")}
    assert set(sections) == {"Installation", "Factory reset", "Error codes", "Maintenance", "Warranty"}
    assert (
        "hold the power button for ten seconds until the status light turns amber"
        in sections["Factory reset"].page_content
    )
    assert sections["Warranty"].metadata["page"] == 1


def test_pdf_table(load):
    table = only(load("media/investor_report_q4_2025.pdf"), "table")
    assert "Region: Asia Pacific; Revenue in million dollars: 139; Growth: 24 percent." in table.page_content
    assert table.metadata["section"] == "Table 1. Revenue by region in 2025"


@pytest.mark.parametrize(
    ("file", "values"),
    [
        ("media/investor_report_q4_2025.pdf", "Q1: 173; Q2: 183; Q3: 193; Q4: 201"),
        ("media/acoustic_leak_detection_paper.pdf", "Quiet: 97; Normal: 94; Loud: 81"),
        ("media/energy_use_chart.png", "HX-200: 4.1; HX-350: 6.8; HX-500: 9.4"),
    ],
)
def test_chart_values_are_paired_with_their_labels(load, file, values):
    chart = only(load(file, "Energy use chart"), "chart")
    assert values in chart.page_content


def test_diagram_labels_keep_their_order(load):
    diagram = only(load("media/hx350_service_manual.pdf"), "diagram").page_content
    positions = [
        diagram.index(part) for part in ("Intake filter", "Booster pump", "Heat exchanger", "Return valve")
    ]
    assert positions == sorted(positions)


def test_pictures_are_stored_for_vision_models(load, tmp_path):
    chart = only(load("media/energy_use_chart.png", "Energy use chart"), "chart")
    assert (tmp_path / chart.metadata["asset"]).read_bytes().startswith(b"\x89PNG")


def test_scanned_page_is_read(load):
    text = only(load("media/scanned_delivery_note.pdf"), "image").page_content
    for line in (
        "Supplier: Brightwater Castings",
        "Quantity delivered: 140 units",
        "Damaged on arrival: 3 units",
        "Received by: Lucas Okafor",
    ):
        assert line in text


def test_speech_is_transcribed_with_timestamps(load):
    audio = only(load("media/earnings_call_q3_2025.mp3"), "audio")
    for figure in ("193 million", "212 million", "45 million", "60 cents"):
        assert figure in audio.page_content
    assert audio.metadata["start"] == 0
    assert audio.metadata["end"] > 15


def test_video_yields_speech_and_every_slide(load):
    passages = load("media/lockout_training.mp4")
    text = " ".join(p.page_content for p in passages)
    assert "wait 5 minutes, so that the pressure" in text
    slides = [p for p in passages if p.page_content.startswith("Shown on screen")]
    assert [s.page_content.split(": ", 1)[1] for s in slides] == [
        "Safe pump service / Lockout training",
        "Step 1 / Lock the main switch",
        "Step 2 / Wait 5 minutes",
        "Step 3 / Emergency number 5550",
    ]
    assert [s.metadata["start"] for s in slides] == sorted(s.metadata["start"] for s in slides)


@pytest.mark.parametrize(
    "name", ["broken.pdf", "broken.png", "broken.mp3", "broken.mp4", "broken.txt", "broken.csv"]
)
def test_damaged_files_are_reported(tmp_path, reasoner, name):
    file = tmp_path / name
    file.write_bytes(b"\xff\xfe\x00\x81" * 200)
    with pytest.raises(UnreadableDocumentError):
        load_file(file, "Broken", reasoner)


def test_unknown_formats_are_refused(tmp_path, reasoner):
    with pytest.raises(UnsupportedDocumentError, match="exe"):
        load_file(tmp_path / "program.exe", "Program", reasoner)
