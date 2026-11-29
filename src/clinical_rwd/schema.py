from enum import Enum
from pydantic import BaseModel, Field, model_validator

class Assertion(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"
    UNCERTAIN = "uncertain"

class Temporality(str, Enum):
    CURRENT = "current"
    HISTORICAL = "historical"
    UNKNOWN = "unknown"

class ClinicalFact(BaseModel):
    note_id: str
    concept: str
    assertion: Assertion
    temporality: Temporality
    evidence: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_offsets(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        if len(self.evidence) != self.end_char - self.start_char:
            raise ValueError("evidence length must match offsets")
        return self

class NoteExtraction(BaseModel):
    note_id: str
    facts: list[ClinicalFact] = Field(default_factory=list)
