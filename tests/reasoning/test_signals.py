import pytest

from apps.reasoning import signals as sig


@pytest.mark.parametrize(
    ("question", "parts"),
    [
        (
            "Compare the termination notice and liability cap in the Nordwind and Castellan agreements.",
            [
                "termination notice Nordwind agreement",
                "liability cap Nordwind agreement",
                "termination notice Castellan agreement",
                "liability cap Castellan agreement",
            ],
        ),
        (
            "How did the operating margin change between 2024 and 2025, and what drove the change?",
            ["the operating margin 2024", "the operating margin 2025", "what drove the change"],
        ),
        ("What is the difference between the HX-200 and the HX-350?", ["HX-200", "HX-350"]),
        ("How long is parental leave?", ["How long is parental leave"]),
    ],
)
def test_questions_are_split_into_parts(question, parts):
    assert [part.text for part in sig.decompose(question)] == parts


def test_pronouns_are_resolved_from_the_question_when_possible():
    [_, second] = sig.decompose(
        "How many late deliveries did Nordwind Components have, and what does its contract say?"
    )
    assert second.text.endswith("(Nordwind Components)")
    assert not second.open_reference


def test_pronouns_that_need_evidence_are_marked():
    [_, second] = sig.decompose("Which supplier was late most often, and what penalty does its contract set?")
    assert second.open_reference


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the warranty on the HX-900 pump?", ["HX-900"]),
        (
            "What does Section 14.2 of the Master Services Agreement say?",
            ["14.2", "Master Services Agreement"],
        ),
        ("Hi, could you please tell me what the refund window is?", []),
        ("How many vacation days do staff get?", []),
    ],
)
def test_anchors_are_names_codes_and_numbers(question, expected):
    assert [anchor.text for anchor in sig.anchors(question)] == expected


@pytest.mark.parametrize(
    ("question", "passage", "possible"),
    [
        ("Who approved the change CHG-4471?", "The outage was caused by change CHG-4471.", False),
        ("Who approved the change CHG-4471?", "It was approved by Farida Rahman.", True),
        ("How many units were damaged?", "Some units were damaged.", False),
        ("How many units were damaged?", "Three units were damaged.", True),
    ],
)
def test_a_passage_must_hold_the_kind_of_thing_that_is_asked_for(question, passage, possible):
    assert sig.could_answer(question, passage) is possible


@pytest.mark.parametrize(
    ("question", "result"),
    [
        ("What is 17 * 23?", "391"),
        ("15% of 240", "36"),
        ("10 divided by 4", "2.5"),
        ("What is 5 / 0?", None),
        ("What is the 2 + 2 policy?", None),
    ],
)
def test_calculations(question, result):
    assert sig.calculate(question) == result


def test_lead_time_is_not_a_relationship():
    assert sig.asks_about_relationship("Who leads the platform team?")
    assert not sig.asks_about_relationship("What is the lead time of the motor?")
    assert sig.relations_asked_for("What is the lead time of the motor?") == set()
