"""
glossary.py - every lab test, condition and medicine in our synthetic data, with key
facts about each and links to trusted pages where patients can learn more.

Where the facts come from (NOT from an LLM):
    Each fact is a short paraphrase of a public patient-information page written and
    reviewed by health professionals, and every fact carries the link it came from:
        healthdirect   Australian Government health information service
        MedlinePlus    US National Library of Medicine
        NHS            UK National Health Service
    An LLM (Claude) helped find and summarise the pages; the link next to every fact lets
    anyone check it against the original. Facts are kept short and general, the way a
    patient leaflet puts them, not clinical detail.

How it's used: the links are shown in the app as "learn more" next to each explanation
(written by scripts/explain_terms.py). The key facts are kept as a reference for checking
explanations by hand.
"""

from dataclasses import dataclass
from typing import Literal

# =============================================================================
# SOURCES (one constant per page, so each link is written once)
# =============================================================================

HD = "https://www.healthdirect.gov.au"
MP = "https://medlineplus.gov/lab-tests"
NHS = "https://www.nhs.uk/medicines"

HD_HBA1C = f"{HD}/hba1c-test"
HD_GLUCOSE = f"{HD}/blood-glucose-test"
HD_KIDNEY_TESTS = f"{HD}/kidney-function-tests"
HD_THYROID_TESTS = f"{HD}/thyroid-function-tests"
HD_CHOLESTEROL = f"{HD}/what-is-cholesterol"
HD_TYPE2 = "https://healthdirect.gov.au/type-2-diabetes"
HD_CKD = f"{HD}/chronic-kidney-disease"
HD_BP = "https://healthdirect.gov.au/high-blood-pressure-hypertension"
HD_HYPOTHYROID = f"{HD}/hypothyroidism"
MP_CREATININE = f"{MP}/creatinine-test/"
MP_UACR = f"{MP}/microalbumin-creatinine-ratio"
MP_SODIUM = f"{MP}/sodium-blood-test"
MP_POTASSIUM = f"{MP}/potassium-blood-test/"
MP_ALT = f"{MP}/alt-blood-test"
MP_AST = f"{MP}/ast-test/"
MP_CK = f"{MP}/creatine-kinase"
MP_T4 = f"{MP}/thyroxine-t4-test"
MP_HB = f"{MP}/hemoglobin-test"
NHS_METFORMIN = f"{NHS}/metformin/"
NHS_EMPAGLIFLOZIN = f"{NHS}/empagliflozin/common-questions-about-empagliflozin/"
NHS_PERINDOPRIL = f"{NHS}/perindopril/about-perindopril/"
NHS_PERINDOPRIL_HOW = f"{NHS}/perindopril/how-and-when-to-take-perindopril/"
NHS_ATORVASTATIN = f"{NHS}/atorvastatin/"
NHS_ROSUVASTATIN = f"{NHS}/rosuvastatin/"
NHS_LEVOTHYROXINE = f"{NHS}/levothyroxine/"
NHS_AMLODIPINE = f"{NHS}/amlodipine/"


# =============================================================================
# DATA SHAPES
# =============================================================================

@dataclass(frozen=True)
class KeyFact:
    """One fact about a term, and the page it comes from."""
    text: str
    source: str


@dataclass(frozen=True)
class GlossaryTerm:
    """
    One term the app can explain.

    Fields:
        term:      The name shown to users, e.g. "eGFR".
        category:  "test", "condition" or "medicine".
        facts:     Key facts about the term (usually 3), each with its source link.
        code:      For lab tests, the standard test code (e.g. "EGFR"), linking the
                   term to catalog.TESTS. None for conditions and medicines.
    """
    term: str
    category: Literal["test", "condition", "medicine"]
    facts: tuple[KeyFact, ...]
    code: str | None = None


def _facts(source: str, *texts: str) -> tuple[KeyFact, ...]:
    """Several facts from the same page: _facts(URL, "fact 1", "fact 2")."""
    return tuple(KeyFact(t, source) for t in texts)


# =============================================================================
# THE TERMS
# =============================================================================

GLOSSARY: list[GlossaryTerm] = [
    # ---- Lab tests (one per code in catalog.TESTS) ---------------------------
    GlossaryTerm("HbA1c", "test", code="HBA1C", facts=_facts(
        HD_HBA1C,
        "Shows average blood sugar (glucose) over roughly the past 2 to 3 months (8 to 12 weeks)",
        "Used to diagnose type 2 diabetes and to monitor blood sugar control in people with diabetes",
        "Higher levels are linked to a greater risk of complications such as eye, kidney and nerve damage")),
    GlossaryTerm("Fasting glucose", "test", code="GLU_F", facts=_facts(
        HD_GLUCOSE,
        "Measures the amount of glucose (sugar) in the blood",
        "Fasting means nothing to eat for at least 8 hours before the test (water is allowed)",
        "High blood glucose is often linked to diabetes or pre-diabetes")),
    GlossaryTerm("Creatinine", "test", code="CREAT", facts=_facts(
        MP_CREATININE,
        "A waste product the body makes when muscles work",
        "Healthy kidneys filter it out of the blood into the urine",
        "A high level can mean the kidneys are not filtering well (but dehydration, "
        "hard exercise or a high-meat diet can also raise it)")),
    GlossaryTerm("eGFR", "test", code="EGFR", facts=_facts(
        HD_KIDNEY_TESTS,
        "Estimates how well the kidneys filter waste from the blood",
        "Calculated from the creatinine result",
        "A lower result may suggest reduced kidney function")),
    GlossaryTerm("Urine albumin/creatinine ratio (ACR)", "test", code="UACR", facts=_facts(
        MP_UACR,
        "Albumin is a protein; healthy kidneys let very little of it into the urine",
        "The test compares the amount of albumin in urine with creatinine",
        "More albumin in the urine can be an early sign of kidney disease")),
    GlossaryTerm("Sodium", "test", code="NA", facts=_facts(
        MP_SODIUM,
        "An electrolyte (a mineral in body fluids) that helps control the body's fluid balance",
        "Helps nerves and muscles work properly",
        "The kidneys remove extra sodium in urine, keeping blood levels in a narrow range")),
    GlossaryTerm("Potassium", "test", code="K", facts=_facts(
        MP_POTASSIUM,
        "An electrolyte that helps the nerves, heart and muscles work properly",
        "Levels that are too high or too low can cause an irregular heartbeat",
        "Kidney disease and some medicines can raise potassium")),
    GlossaryTerm("Total cholesterol", "test", code="CHOL", facts=_facts(
        HD_CHOLESTEROL,
        "Cholesterol is a fat made mostly by the liver, and also comes from some foods",
        "Measured in a blood test (lipid profile) together with LDL, HDL and triglycerides",
        "High cholesterol usually causes no symptoms, so a blood test is the main way to find it")),
    GlossaryTerm("LDL cholesterol", "test", code="LDL", facts=_facts(
        HD_CHOLESTEROL,
        "Often called 'bad' cholesterol",
        "It can leave cholesterol in artery walls, building up plaque",
        "Too much LDL increases the risk of heart disease and stroke")),
    GlossaryTerm("HDL cholesterol", "test", code="HDL", facts=_facts(
        HD_CHOLESTEROL,
        "Often called 'good' cholesterol",
        "It carries cholesterol back to the liver so it can be removed")),
    GlossaryTerm("Triglycerides", "test", code="TRIG", facts=_facts(
        HD_CHOLESTEROL,
        "A type of fat in the blood",
        "High levels can increase the risk of heart disease",
        "Usually tested together with cholesterol")),
    GlossaryTerm("ALT", "test", code="ALT", facts=_facts(
        MP_ALT,
        "An enzyme found mainly in the liver",
        "Damaged liver cells release ALT into the blood, so a high level may point to liver injury or disease",
        "Certain medicines, such as some cholesterol medicines, can raise it")),
    GlossaryTerm("AST", "test", code="AST", facts=_facts(
        MP_AST,
        "An enzyme found mainly in the liver, but also in the heart, muscles and other tissues",
        "Damage to the liver or other AST-containing cells releases it into the blood, raising the level",
        "Usually tested together with ALT")),
    GlossaryTerm("Creatine kinase (CK)", "test", code="CK", facts=_facts(
        MP_CK,
        "An enzyme found mostly in the muscles, with smaller amounts in the heart and brain",
        "A high level usually means muscle damage",
        "Intense exercise and some medicines, including statins, can raise it")),
    GlossaryTerm("TSH", "test", code="TSH", facts=_facts(
        HD_THYROID_TESTS,
        "A hormone made by the pituitary gland in the brain that tells the thyroid to make its hormones",
        "A high TSH may point to an underactive thyroid (or too little thyroid medicine)",
        "Used to check that the dose of thyroid replacement medicine is right")),
    GlossaryTerm("Free T4", "test", code="FT4", facts=_facts(
        MP_T4,
        "T4 (thyroxine) is the main hormone made by the thyroid; free T4 is the active form",
        "A low free T4 may point to an underactive thyroid (hypothyroidism)",
        "Usually tested together with TSH")),
    GlossaryTerm("Haemoglobin", "test", code="HB", facts=_facts(
        MP_HB,
        "A protein in red blood cells",
        "It carries oxygen from the lungs to the rest of the body",
        "A low level can point to anaemia")),

    # ---- Conditions ----------------------------------------------------------
    GlossaryTerm("Type 2 diabetes", "condition", facts=_facts(
        HD_TYPE2,
        "The body's cells respond poorly to insulin, or the pancreas makes less insulin, "
        "so glucose builds up in the blood",
        "Many people have no symptoms at first",
        "Managed with healthy lifestyle changes and often medicines, which help prevent "
        "complications such as heart, kidney, eye and nerve damage")),
    GlossaryTerm("Chronic kidney disease", "condition", facts=_facts(
        HD_CKD,
        "Kidney damage that lasts more than 3 months, with kidney function slowly declining",
        "Diabetes and high blood pressure are common causes",
        "Often has no symptoms early on; found with blood tests (such as eGFR) and urine tests "
        "(such as albumin)")),
    GlossaryTerm("High blood pressure (hypertension)", "condition", facts=_facts(
        HD_BP,
        "Blood pressure that is consistently higher than normal (above 140/90 mmHg)",
        "Usually causes no symptoms",
        "Untreated, it raises the risk of heart attack, stroke and kidney disease")),
    GlossaryTerm("High cholesterol", "condition", facts=_facts(
        HD_CHOLESTEROL,
        "Too much LDL cholesterol can damage the arteries and raise the risk of heart disease and stroke",
        "Usually causes no symptoms, so it is found with a blood test",
        "Treated with lifestyle changes and, often, medicines such as statins")),
    GlossaryTerm("Underactive thyroid (hypothyroidism)", "condition", facts=_facts(
        HD_HYPOTHYROID,
        "The thyroid gland does not make enough thyroid hormone",
        "Common symptoms include tiredness, weight gain and feeling cold",
        "Usually treated with daily thyroid hormone replacement, often for life")),

    # ---- Medicines -----------------------------------------------------------
    GlossaryTerm("Metformin", "medicine", facts=_facts(
        NHS_METFORMIN,
        "Used to treat type 2 diabetes",
        "Works by lowering blood sugar",
        "Common side effects are stomach problems such as nausea, diarrhoea and stomach pain")),
    GlossaryTerm("Empagliflozin", "medicine", facts=_facts(
        NHS_EMPAGLIFLOZIN,
        "Lowers blood sugar by making the kidneys pass extra sugar out in the urine",
        "Used for type 2 diabetes, and also for heart failure and chronic kidney disease",
        "Can help slow chronic kidney disease and protect the heart")),
    GlossaryTerm("Perindopril", "medicine", facts=(
        KeyFact("An ACE inhibitor, used to treat high blood pressure", NHS_PERINDOPRIL),
        KeyFact("Relaxes and widens blood vessels, which lowers blood pressure", NHS_PERINDOPRIL),
        KeyFact("Blood tests may check kidney function and potassium levels", NHS_PERINDOPRIL_HOW),
    )),
    GlossaryTerm("Atorvastatin", "medicine", facts=_facts(
        NHS_ATORVASTATIN,
        "A statin: a medicine that lowers cholesterol",
        "Helps prevent heart attacks and strokes",
        "Side effects can include muscle aches; rarely, liver or muscle inflammation")),
    GlossaryTerm("Rosuvastatin", "medicine", facts=_facts(
        NHS_ROSUVASTATIN,
        "A statin: a medicine that lowers cholesterol",
        "Helps prevent heart attacks and strokes",
        "Side effects can include muscle aches; rarely, liver or muscle inflammation")),
    GlossaryTerm("Levothyroxine", "medicine", facts=(
        KeyFact("Used to treat an underactive thyroid", NHS_LEVOTHYROXINE),
        KeyFact("Regular blood tests check that the dose is right", NHS_LEVOTHYROXINE),
        KeyFact("Calcium and iron supplements can interfere with it", NHS_LEVOTHYROXINE),
    )),
    GlossaryTerm("Amlodipine", "medicine", facts=_facts(
        NHS_AMLODIPINE,
        "A calcium-channel blocker used to treat high blood pressure",
        "Relaxes and widens blood vessels so blood flows more easily",
        "A common side effect is swelling of the ankles, feet or legs")),
]