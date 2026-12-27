"""What the wording of a question reveals. Pure functions used by the offline reasoner."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from apps.core.text import normalise

_QUESTION_WORDS = r"(?:what|which|who|whom|whose|when|where|why|how|does|do|did|is|are|was|were|can|has|have)"

_LEGAL_REFERENCE = re.compile(
    r"(?:\b(?:section|clause|article|annex|schedule|paragraph|regulation|rule)s?|§)\s*(?:no\.?\s*)?\d+(?:[./]\d+)*",
    re.I,
)
_EXACT_CODE = re.compile(r"\b(?:code|form|ticket|invoice|change|case)\s+(?:no\.?\s*)?[A-Z]{1,5}-\d+", re.I)
_COMPARISON = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|differ(?:s|ent|ence|ences)?|better than|worse than)\b"
    r"|\bchanged? (?:between|from)\b",
    re.I,
)
_RELATION = re.compile(
    r"\b(?:connect(?:ed|ion|ions)|link(?:ed|s)?|related|relationship|own(?:s|ed|er|ership)?|controls?|shareholders?"
    r"|reports? to|manager|suppl(?:y|ies|ied|ier|iers)|depends?|dependent|affected|impact(?:ed)?|upstream|downstream"
    r"|shar(?:e|es|ed|ing)|same (?:device|address|director)|responsible for|leads?(?! time)|look(?:s|ing)? after|maintains?|in charge of)\b",
    re.I,
)
_AGGREGATE = re.compile(
    r"\b(?:how many|how much|number of|total|sum of|average|mean|most|fewest|highest|lowest|top \d+|per (?:month|quarter"
    r"|supplier|category|region))\b",
    re.I,
)
_SMALL_TALK = re.compile(
    r"^(?:hi|hello|hey|thanks|thank you|good (?:morning|afternoon|evening)|bye|how are you)\b"
    r"|\b(?:who are you|what can you (?:do|help)|what do you do)\b",
    re.I,
)
_PRONOUN = re.compile(r"\b(?:it|its|they|their|them|this|that|behind it|he|she|his|her)\b", re.I)
_LEADING_COURTESY = re.compile(
    r"^(?:(?:hi|hello|hey)[,!. ]+)?(?:(?:please|kindly|can you|could you|would you|i(?:'d| would) like to know|"
    r"i need to know|do you know|tell me|let me know|explain|i was wondering)(?: please| tell me| explain| if you know)?[, ]+)+",
    re.I,
)


# Words that point at a relationship type of the knowledge graph.
_RELATION_WORDS = {
    "OWNS": re.compile(r"\b(?:own|control|shareholder|belong)", re.I),
    "REPORTS_TO": re.compile(r"\b(?:report|manager|boss|supervis)", re.I),
    "LEADS": re.compile(r"\b(?:leads?(?! time)|led|heads?)\b", re.I),
    "RESPONSIBLE_FOR": re.compile(r"\b(?:responsible|look(?:s|ing)? after|maintain|in charge)", re.I),
    "SUPPLIES": re.compile(r"\bsuppl", re.I),
    "TRANSFERRED_TO": re.compile(r"\b(?:transfer|paid|sent money|payment)", re.I),
    "DEPENDS_ON": re.compile(r"\b(?:depend|rel(?:y|ies) on)", re.I),
}


def relations_asked_for(question: str) -> set[str]:
    return {relation for relation, words in _RELATION_WORDS.items() if words.search(question)}


def cites_exact_reference(question: str) -> bool:
    return bool(_LEGAL_REFERENCE.search(question) or _EXACT_CODE.search(question))


def is_comparison(question: str) -> bool:
    return bool(_COMPARISON.search(question))


def asks_about_relationship(question: str) -> bool:
    return bool(_RELATION.search(question))


def asks_for_aggregate(question: str) -> bool:
    return bool(_AGGREGATE.search(question))


def is_small_talk(question: str) -> bool:
    return bool(_SMALL_TALK.search(question.strip()))


def strip_courtesy(question: str) -> str:
    """ "Could you please tell me what the fee is?" becomes "what the fee is?"."""
    return _LEADING_COURTESY.sub("", question.strip()) or question.strip()


# --- Anchors ------------------------------------------------------------------------------------

_IDENTIFIER = re.compile(r"\b(?=[A-Za-z-]*\d)(?=[\d-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b")
_DOTTED = re.compile(r"\b\d+(?:[./]\d+)+\b")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_NAME = re.compile(r"[A-Z][\w&-]*(?:\s+[A-Z][\w&-]*)*")
_NOT_A_NAME = re.compile(
    rf"^(?:{_QUESTION_WORDS}|compare|summari[sz]e|explain|list|show|tell|describe|according|in|on|for|if|under|find"
    r"|give|please|should|will|would|could|the|a|an|i|my|our|we|at|from|by|and"
    r"|section|clause|article|annex|schedule|paragraph|regulation|rule)$",
    re.I,
)
_DATE_WORD = re.compile(
    r"^(?:january|february|march|april|may|june|july|august|september|october|november|december"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday)$",
    re.I,
)
_EQUIVALENT = {"q1": "first quarter", "q2": "second quarter", "q3": "third quarter", "q4": "fourth quarter"}


@dataclass(frozen=True)
class Anchor:
    """A name, code, year or clause number that the evidence must also contain.

    A passage about the HX-200 can look very relevant to a question about the HX-900. Similarity
    models miss that, so anchors are checked exactly.
    """

    text: str
    is_name: bool
    # A single capitalised word that opens a sentence may be a name or just grammar.
    uncertain: bool = False

    def found_in(self, normalised_text: str) -> bool:
        padded = f" {normalised_text} "
        variants = [normalise(self.text)]
        if variants[0] in _EQUIVALENT:
            variants.append(_EQUIVALENT[variants[0]])
        return any(all(f" {word} " in padded for word in variant.split()) for variant in variants)


def anchors(question: str) -> list[Anchor]:
    found = [
        Anchor(m.group(), is_name=False) for p in (_IDENTIFIER, _DOTTED, _YEAR) for m in p.finditer(question)
    ]
    taken = {a.text for a in found}
    for sentence in re.split(r"[.?!]\s+", re.sub(r"['\u2019]s\b", "", strip_courtesy(question))):
        for match in _NAME.finditer(sentence):
            words = [w for w in match.group().split() if w not in taken]
            opens_sentence = match.start() == 0 and len(words) == 1
            while words and _NOT_A_NAME.match(words[0]):
                words.pop(0)
            if words:
                is_name = not _DATE_WORD.match(words[0])
                found.append(Anchor(" ".join(words), is_name, uncertain=is_name and opens_sentence))
    return list(dict.fromkeys(found))


def names_introduced(text: str, question: str) -> list[str]:
    """Codes and names that the text mentions and the question does not, codes first."""
    known = normalise(question)
    codes = [m.group() for m in _IDENTIFIER.finditer(text)]
    names = []
    for match in _NAME.finditer(text):
        words = [w for w in match.group().split() if not _NOT_A_NAME.match(w)]
        starts_sentence = match.start() == 0 or text[: match.start()].rstrip().endswith((".", "!", "?"))
        # A lone capitalised word at the start of a sentence is grammar, not a name.
        if words and not (starts_sentence and len(words) == 1) and not _DATE_WORD.match(words[0]):
            names.append(" ".join(words))
    return [n for n in dict.fromkeys(codes + names) if normalise(n) not in known]


_ASKS_PROCEDURE = re.compile(r"\bhow (?:do|can|should|to)\b|\bwhat (?:happens|should i do)\b", re.I)
_ASKS_WHO = re.compile(r"\bwho(?:m|se)?\b", re.I)
_ASKS_QUANTITY = re.compile(
    r"\bhow (?:many|much|long|often|fast|quickly|soon|old|far)\b|\bwhat percentage\b", re.I
)
_QUANTITY = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|sixty|ninety|half|once"
    r"|twice|daily|weekly|monthly|immediately|same day)\b",
    re.I,
)


def asks_for_procedure(question: str) -> bool:
    """Steps and consequences, which documents usually spread over consecutive sentences."""
    return bool(_ASKS_PROCEDURE.search(question))


def could_answer(question: str, passage: str) -> bool:
    """Whether the passage holds the kind of thing that is asked for: a name for "who", a figure for "how many".

    A sentence about a change scores as relevant to "who approved the change" even when it names nobody.
    """
    if _ASKS_WHO.search(question):
        return any(not any(c.isdigit() for c in name) for name in names_introduced(passage, question))
    if _ASKS_QUANTITY.search(question):
        return bool(_QUANTITY.search(passage))
    return True


def cited_by(question: str, heading: str) -> bool:
    """Whether the heading is the clause, article or code that the question cites.

    Asking for a clause by its number is asking for that clause, whatever a similarity model thinks.
    """
    if not cites_exact_reference(question):
        return False
    references = [a for a in anchors(question) if any(c.isdigit() for c in a.text)]
    return bool(references) and all(reference.found_in(normalise(heading)) for reference in references)


def without_names(question: str) -> str:
    """The question with names, codes and years removed: "How much did we spend with in?"."""
    for anchor in anchors(question):
        question = question.replace(anchor.text, " ")
    return " ".join(question.split())


# --- Decomposition ------------------------------------------------------------------------------

_CLAUSE_BREAK = re.compile(
    rf"\?\s+|;\s+|,?\s+(?:and|but)\s+(?={_QUESTION_WORDS}\b)|,\s+(?={_QUESTION_WORDS}\b)", re.I
)
_COMPARE = re.compile(
    r"^compare (?:the )?(?P<what>.+?) (?:in|of|between|for|under|across) (?:the )?(?P<a>.+?) and (?:the )?(?P<b>.+)$",
    re.I,
)
_CHANGE = re.compile(
    r"^how (?:did|has|have) (?P<what>.+?) changed? (?:between|from) (?P<a>.+?) (?:and|to) (?P<b>.+)$", re.I
)
_DIFFERENCE = re.compile(
    r"^(?:what (?:is|are) the differences? (?P<what>)between|how (?P<x>)(?:does|do)) (?:the )?(?P<a>.+?)"
    r" (?:and|differ from) (?:the )?(?P<b>.+)$",
    re.I,
)


@dataclass(frozen=True)
class Part:
    """One thing the question asks for."""

    text: str
    # The part says "its" or "it" and nothing in the question names what that is, so the name has
    # to come from evidence found for an earlier part. This is what makes a question multi-hop.
    open_reference: bool = False


def _split_items(text: str) -> list[str]:
    return [item for item in re.split(r",\s*(?:and\s+)?|\s+and\s+", text) if item]


def _comparison_parts(clause: str) -> list[str]:
    for pattern in (_COMPARE, _CHANGE, _DIFFERENCE):
        match = pattern.match(clause)
        if not match:
            continue
        first, second = match["a"].strip(), match["b"].strip()
        # "the Nordwind and Castellan agreements": both items share the plural noun.
        noun = second.split()[-1]
        if len(second.split()) > 1 and noun.endswith("s") and noun.lower() not in first.lower():
            first, second = f"{first} {noun[:-1]}", f"{second[: -len(noun)]}{noun[:-1]}"
        topics = _split_items(match["what"]) or [""]
        return [f"{topic} {item}".strip() for item in (first, second) for topic in topics]
    return [clause]


def decompose(question: str) -> list[Part]:
    """Split a question into the separate things it asks for, resolving pronouns where possible."""
    clauses = [c.strip(" ,?.") for c in _CLAUSE_BREAK.split(strip_courtesy(question))]
    parts: list[Part] = []
    names: list[str] = []
    for clause in filter(None, clauses):
        for text in _comparison_parts(clause):
            own_names = [a.text for a in anchors(text) if a.is_name or _IDENTIFIER.fullmatch(a.text)]
            if parts and not own_names and _PRONOUN.search(text):
                parts.append(
                    Part(f"{text} ({', '.join(names)})") if names else Part(text, open_reference=True)
                )
            else:
                parts.append(Part(text))
            names.extend(n for n in own_names if n not in names)
    return parts or [Part(question)]


def mentions(question: str, names: Iterable[str]) -> list[str]:
    """The given names that occur in the question, longest first, without overlaps."""
    remaining = f" {normalise(question)} "
    found = []
    for name in sorted(names, key=len, reverse=True):
        key = f" {normalise(name)} "
        if key.strip() and key in remaining:
            found.append(name)
            remaining = remaining.replace(key, " | ")
    return found


# --- Arithmetic ---------------------------------------------------------------------------------

_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
_PERCENT_OF = re.compile(rf"({_NUMBER})\s*(?:%|percent)\s+of\s+({_NUMBER})", re.I)
_BINARY = re.compile(
    rf"({_NUMBER})\s*(\+|-|\*|x|×|/|÷|plus|minus|times|multiplied by|divided by)\s*({_NUMBER})", re.I
)
_OPERATIONS = {
    **dict.fromkeys(("+", "plus"), lambda a, b: a + b),
    **dict.fromkeys(("-", "minus"), lambda a, b: a - b),
    **dict.fromkeys(("*", "x", "×", "times", "multiplied by"), lambda a, b: a * b),
    **dict.fromkeys(("/", "÷", "divided by"), lambda a, b: a / b if b else None),
}


def calculate(question: str) -> str | None:
    """The result of a one-step calculation, or None when the question is not one."""
    text = re.sub(
        r"^(?:what(?:'s| is)|calculate|compute|how much is)\s+", "", question.strip(" ?."), flags=re.I
    )
    number = lambda s: float(s.replace(",", ""))  # noqa: E731
    if match := _PERCENT_OF.fullmatch(text):
        result = number(match[1]) / 100 * number(match[2])
    elif match := _BINARY.fullmatch(text):
        result = _OPERATIONS[match[2].lower()](number(match[1]), number(match[3]))
    else:
        return None
    return None if result is None else f"{result:,.6g}" if result % 1 else f"{result:,.0f}"


def join_names(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
