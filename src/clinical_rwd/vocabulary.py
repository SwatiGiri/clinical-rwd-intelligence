
LAB_CODES = {
    "38483-4": "Creatinine",
    "6299-2": "Urea nitrogen",
    "2339-0": "Glucose",
    "20565-8": "Carbon dioxide",
    "2069-3": "Chloride",
    "2947-0": "Sodium",
    "6298-4": "Potassium",
    "49765-1": "Calcium",
    "18262-6": "LDL cholesterol",
    "2571-8": "Triglycerides",
    "2085-9": "HDL cholesterol",
    "2093-3": "Total cholesterol",
    "4548-4": "Hemoglobin A1c",
    "718-7": "Hemoglobin",
    "32207-3": "Platelet distribution width",
    "32623-1": "Mean platelet volume",
    "786-4": "MCHC",
    "785-6": "MCH",
    "777-3": "Platelet count",
}


def is_laboratory_result(code: str) -> bool:
    return code in LAB_CODES


def get_lab_name(code: str) -> str:
    return LAB_CODES[code]
