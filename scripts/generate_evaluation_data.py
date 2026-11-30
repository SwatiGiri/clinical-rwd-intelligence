import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "synthetic_notes" / "sample_notes.jsonl"
GOLD = ROOT / "data" / "synthetic_notes" / "evaluation_gold.jsonl"

TEMPLATES = [
    ("Patient reports fatigue and dizziness for three days. Denies chest pain.", [{"concept":"fatigue","assertion":"present","temporality":"current"},{"concept":"dizziness","assertion":"present","temporality":"current"},{"concept":"chest pain","assertion":"absent","temporality":"current"}]),
    ("History of anemia, now resolved. No shortness of breath today.", [{"concept":"anemia","assertion":"present","temporality":"historical"},{"concept":"shortness of breath","assertion":"absent","temporality":"current"}]),
    ("Possible type 2 diabetes mellitus; follow-up testing is planned. Patient reports no fatigue.", [{"concept":"type 2 diabetes","assertion":"uncertain","temporality":"current"},{"concept":"fatigue","assertion":"absent","temporality":"current"}]),
    ("Patient has a prior history of chest pain. Currently reports shortness of breath.", [{"concept":"chest pain","assertion":"present","temporality":"historical"},{"concept":"shortness of breath","assertion":"present","temporality":"current"}]),
    ("No fatigue, dizziness, or dyspnea are noted at this visit.", [{"concept":"fatigue","assertion":"absent","temporality":"current"},{"concept":"dizziness","assertion":"absent","temporality":"current"},{"concept":"shortness of breath","assertion":"absent","temporality":"current"}]),
    ("Patient has active anemia and reports marked fatigue.", [{"concept":"anemia","assertion":"present","temporality":"current"},{"concept":"fatigue","assertion":"present","temporality":"current"}]),
    ("The patient denies dizziness. Chest pain is absent as well.", [{"concept":"dizziness","assertion":"absent","temporality":"current"},{"concept":"chest pain","assertion":"absent","temporality":"current"}]),
    ("Suspected T2DM, but confirmatory laboratory testing is pending.", [{"concept":"type 2 diabetes","assertion":"uncertain","temporality":"current"}]),
    ("Previous type 2 diabetes mellitus, reportedly in remission.", [{"concept":"type 2 diabetes","assertion":"present","temporality":"historical"}]),
    ("History of chest pain in the past. Currently asymptomatic.", [{"concept":"chest pain","assertion":"present","temporality":"historical"}]),
    ("Patient does not report shortness of breath or fatigue.", [{"concept":"shortness of breath","assertion":"absent","temporality":"current"},{"concept":"fatigue","assertion":"absent","temporality":"current"}]),
    ("Possible anemia with pallor and dizziness; no chest pain.", [{"concept":"anemia","assertion":"uncertain","temporality":"current"},{"concept":"dizziness","assertion":"present","temporality":"current"},{"concept":"chest pain","assertion":"absent","temporality":"current"}]),
    ("No known history of anemia or diabetes in the patient.", [{"concept":"anemia","assertion":"absent","temporality":"historical"}]),
    ("Currently nauseated and weak, without fatigue or dizziness.", [{"concept":"fatigue","assertion":"absent","temporality":"current"},{"concept":"dizziness","assertion":"absent","temporality":"current"}]),
    ("Type 2 diabetes is controlled. Patient reports no dyspnea.", [{"concept":"type 2 diabetes","assertion":"present","temporality":"current"},{"concept":"shortness of breath","assertion":"absent","temporality":"current"}]),
    ("Question of T2DM; patient has not noticed fatigue or weight loss.", [{"concept":"type 2 diabetes","assertion":"uncertain","temporality":"current"},{"concept":"fatigue","assertion":"absent","temporality":"current"}]),
    ("Prior anemia, now resolved, with new onset dizziness today.", [{"concept":"anemia","assertion":"present","temporality":"historical"},{"concept":"dizziness","assertion":"present","temporality":"current"}]),
    ("Shortness of breath began yesterday. Denies chest pain and fatigue.", [{"concept":"shortness of breath","assertion":"present","temporality":"current"},{"concept":"chest pain","assertion":"absent","temporality":"current"},{"concept":"fatigue","assertion":"absent","temporality":"current"}]),
    ("Patient reports fatigue. No evidence of anemia, dizziness, or dyspnea.", [{"concept":"fatigue","assertion":"present","temporality":"current"},{"concept":"anemia","assertion":"absent","temporality":"current"},{"concept":"dizziness","assertion":"absent","temporality":"current"},{"concept":"shortness of breath","assertion":"absent","temporality":"current"}]),
    ("Chest pain was previously present, but was resolved last year.", [{"concept":"chest pain","assertion":"present","temporality":"historical"}]),
    ("T2DM is present and well controlled. History of fatigue.", [{"concept":"type 2 diabetes","assertion":"present","temporality":"current"},{"concept":"fatigue","assertion":"present","temporality":"historical"}]),
    ("Anemia is possible, although hemoglobin results are pending.", [{"concept":"anemia","assertion":"uncertain","temporality":"current"}]),
    ("No chest pain, shortness of breath, or dizziness. Fatigue is uncertain.", [{"concept":"chest pain","assertion":"absent","temporality":"current"},{"concept":"shortness of breath","assertion":"absent","temporality":"current"},{"concept":"dizziness","assertion":"absent","temporality":"current"},{"concept":"fatigue","assertion":"uncertain","temporality":"current"}]),
    ("The patient is stable. Negative for fatigue and anemia today.", [{"concept":"fatigue","assertion":"absent","temporality":"current"},{"concept":"anemia","assertion":"absent","temporality":"current"}]),
]

rng = random.Random(20261129)
rows = []
gold_rows = []

for index in range(1, 1001):
    text, facts = rng.choice(TEMPLATES)
    note_id = f"SYN-{index:04d}"
    rows.append({"note_id": note_id, "text": text})
    gold_rows.append({"note_id": note_id, "facts": facts})

with INPUT.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

with GOLD.open("w", encoding="utf-8") as handle:
    for row in gold_rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"Wrote {len(rows)} synthetic notes and {len(gold_rows)} gold records.")
