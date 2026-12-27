"""Offline relationship extraction from plain sentences such as "Kestrel Mining supplies cobalt to
Nordwind Components."

It recognises the relationships listed in RULES between capitalised names or codes. An LLM handles
free-form prose far better; this keeps Graph RAG usable, and testable, without one.
"""

import re
from typing import NamedTuple

from apps.core.text import split_sentences

from .base import Triple

# "Kestrel Mining", "HX-200", "Bank of Verden", "14 Quay Street"
_NAME = r"(?:\d+ (?=[A-Z]))?[A-Z][\w&-]*(?:\s+(?:of\s+)?(?:[A-Z][\w&-]*|\d+(?=\s+[A-Z])))*"
_NAMES = re.compile(_NAME)
_LEADING_WORDS = re.compile(
    r"^(?:The|A|An|In|On|At|Since|Its|Their|His|Her|Both|Our|Account|Device|Director)\s+"
)


_COMPANY_WORDS = re.compile(
    r"\b(?:Bank|Capital|Components|Drives|Group|Holdings|Inc|Industries|Logistics|Ltd|LLC|Metals|Mining|Partners"
    r"|Plc|Shipping|Systems|Trading)\b"
)


def _owner_kind(name: str) -> str:
    """Owners and account holders can be people or companies; the name is the only clue."""
    return "person" if len(name.split()) == 2 and not _COMPANY_WORDS.search(name) else "company"


class Rule(NamedTuple):
    verb: str
    relation: str
    subject_kind: str
    object_kind: str
    reversed: bool = False


_SHARE = r"(?:(?P<detail>\d+(?:\.\d+)? percent) of |all of )?"
RULES = [
    Rule(rf"(?:owns|holds|acquired) {_SHARE}", "OWNS", "owner", "company"),
    Rule(r"is (?:wholly )?(?P<detail>\d+(?:\.\d+)? percent )?owned by ", "OWNS", "company", "owner", True),
    Rule(r"is a director of ", "DIRECTOR_OF", "person", "company"),
    Rule(r"supplies (?:the )?(?P<detail>[a-z][a-z ,-]*?) to ", "SUPPLIES", "company", "company"),
    Rule(r"is supplied by ", "SUPPLIES", "company", "company", True),
    Rule(r"(?:manufactures|makes|builds|assembles) ", "MANUFACTURES", "company", "component"),
    Rule(r"is (?:used|installed|fitted) in ", "USED_IN", "component", "product"),
    Rule(r"reports to ", "REPORTS_TO", "person", "person"),
    Rule(r"(?:leads|heads|manages) ", "LEADS", "person", "team"),
    Rule(r"is led by ", "LEADS", "team", "person", True),
    Rule(r"(?:works in|is a member of|belongs to) ", "MEMBER_OF", "person", "team"),
    Rule(r"(?:maintains|is responsible for|operates) ", "RESPONSIBLE_FOR", "team", "system"),
    Rule(r"(?:depends|relies) on ", "DEPENDS_ON", "system", "system"),
    Rule(r"transferred (?P<detail>[\d,.]+ (?:dollars|euros)) to ", "TRANSFERRED_TO", "account", "account"),
    Rule(r"is held by ", "HELD_BY", "account", "owner"),
    Rule(r"logged in from ", "USES_DEVICE", "account", "device"),
    Rule(r"is registered at ", "REGISTERED_AT", "company", "address"),
    Rule(r"is (?:based|located) in ", "LOCATED_IN", "company", "place"),
]
_COMPILED = [(re.compile(rule.verb), rule) for rule in RULES]


def _names(text: str) -> list[str]:
    return [name for m in _NAMES.finditer(text) if (name := _LEADING_WORDS.sub("", m.group()).strip())]


def extract_triples(text: str) -> list[Triple]:
    triples = []
    for sentence in split_sentences(text):
        for pattern, rule in _COMPILED:
            match = pattern.search(sentence)
            if not match:
                continue
            subjects = _names(sentence[: match.start()])
            # Objects run until the next clause: ", which ..." starts a different statement.
            objects = _names(
                re.split(r",? (?:which|who|where|because|while|when|after|since)\b", sentence[match.end() :])[
                    0
                ]
            )
            if not subjects or not objects:
                continue
            detail = (match.groupdict().get("detail") or "").strip()
            for obj in objects:
                ends = [(subjects[-1], rule.subject_kind), (obj, rule.object_kind)]
                (left, left_kind), (right, right_kind) = reversed(ends) if rule.reversed else ends
                triples.append(
                    Triple(
                        subject=left,
                        subject_kind=_owner_kind(left) if left_kind == "owner" else left_kind,
                        relation=rule.relation,
                        object=right,
                        object_kind=_owner_kind(right) if right_kind == "owner" else right_kind,
                        detail=detail,
                    )
                )
    return triples
