import pytest

from apps.core.text import normalise, split_sentences, tokenize


@pytest.mark.parametrize(
    ("text", "reference"),
    [("Section 14.2(b) applies", "14.2"), ("the HX-200 pump", "hx-200"), ("Regulation 2025/118", "2025/118")],
)
def test_references_stay_in_one_piece(text, reference):
    assert reference in tokenize(text)


def test_words_are_stemmed_and_stopwords_dropped():
    assert tokenize("The agreements were terminated") == tokenize("agreement terminate")


def test_sentences_survive_abbreviations_quotes_and_lists():
    text = 'Dr. Rao works in Oslo, e.g. on pumps. It cost 4.5 million! "Why?" (See Fig. 3.)\n- item one\n- item two'
    assert split_sentences(text) == [
        "Dr. Rao works in Oslo, e.g. on pumps.",
        "It cost 4.5 million!",
        '"Why?"',
        "(See Fig. 3.)",
        "item one",
        "item two",
    ]


def test_names_compare_without_case_punctuation_and_articles():
    assert normalise("The Acme-Holdings") == normalise("acme holdings")
