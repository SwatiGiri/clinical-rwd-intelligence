import re
from dataclasses import dataclass
from clinical_rwd.schema import Assertion, ClinicalFact, Temporality

@dataclass(frozen=True)
class ConceptPattern:
    concept: str
    pattern: re.Pattern[str]

CONCEPTS = [
    ConceptPattern("fatigue", re.compile(r"\bfatigue\b", re.I)),
    ConceptPattern("dizziness", re.compile(r"\bdizziness\b", re.I)),
    ConceptPattern("chest pain", re.compile(r"\bchest pain\b", re.I)),
    ConceptPattern("shortness of breath", re.compile(r"\bshortness of breath\b|\bdyspnea\b", re.I)),
    ConceptPattern("type 2 diabetes", re.compile(r"\btype 2 diabetes(?: mellitus)?\b|\bT2DM\b", re.I)),
    ConceptPattern("anemia", re.compile(r"\banemia\b", re.I)),
]

NEGATION = ("no", "not", "denies", "without", "negative for", "does not report")
UNCERTAINTY = ("possible", "possibly", "may have", "might have", "suspected", "question of")
HISTORICAL = ("history of", "previous", "previously", "in the past", "prior", "resolved")

def _context_before(text: str, start: int, window: int = 55) -> str:
    context = text[max(0, start - window):start]
    boundary = max(context.rfind("."), context.rfind(";"), context.rfind("\n"))
    return context[boundary + 1:].lower()

def _classify(context: str) -> tuple[Assertion, Temporality]:
    candidates = [(context.rfind(cue), Assertion.ABSENT) for cue in NEGATION if cue in context]
    candidates += [(context.rfind(cue), Assertion.UNCERTAIN) for cue in UNCERTAINTY if cue in context]
    assertion = max(candidates, key=lambda item: item[0])[1] if candidates else Assertion.PRESENT
    temporality = Temporality.HISTORICAL if any(cue in context for cue in HISTORICAL) else Temporality.CURRENT
    return assertion, temporality

def extract_facts(note_id: str, text: str) -> list[ClinicalFact]:
    facts = []
    for item in CONCEPTS:
        for match in item.pattern.finditer(text):
            assertion, temporality = _classify(_context_before(text, match.start()))
            facts.append(ClinicalFact(
                note_id=note_id, concept=item.concept, assertion=assertion,
                temporality=temporality, evidence=match.group(0),
                start_char=match.start(), end_char=match.end()
            ))
    return sorted(facts, key=lambda fact: fact.start_char)
