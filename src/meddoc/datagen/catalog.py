"""Clinical catalog: diagnoses, tests, reference ranges, and coverage rules.

This is the domain vocabulary of the whole project. Keeping it in one place
means the generator, the ICD-10 classifier, the policy RAG, and the decision
engine all agree on what "HbA1c" is, what its normal range is, and which
diagnoses it is covered for.

All clinical content here is **synthetic reference material** for a fictional
insurer. It is not clinical guidance and not derived from real patient data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- ICD-10 target classes (M5) --------------------------------------------


@dataclass(frozen=True)
class Diagnosis:
    """A target ICD-10 class and everything needed to generate its content."""

    code: str
    label: str
    short: str
    # Abbreviations and synonyms a doctor would actually write.
    aliases: tuple[str, ...]
    # Common phrasings for "known case of X". These *name* the disease,
    # so they are used for the claim-form style text, not for the
    # classification task -- see ``clinical_templates``.
    note_templates: tuple[str, ...]
    # Notes that describe the patient **without naming the diagnosis**.
    #
    # This is the field that makes the ICD-10 task a real one. A note
    # that says "T2DM, 11 years duration" is trivially classifiable --
    # the class name is in the text. A note that says "polyuria,
    # polydipsia, last HbA1c 9.2" requires the model to know that
    # HbA1c 9.2 means diabetes.
    #
    # Real clinical documentation behaves this way: the diagnosis is
    # the *conclusion*, the note is the *evidence*.
    clinical_templates: tuple[str, ...]
    # Discrete clinical findings that signal this class. Used to
    # sprinkle sign/symptom tokens into the note body.
    findings: tuple[str, ...]
    # Lab tests that are typically ordered for this diagnosis.
    typical_tests: tuple[str, ...]
    # Tests that are NOT covered for this diagnosis under the policy.
    excluded_tests: tuple[str, ...]
    # Diagnosis text shown on the claim form.
    claim_text: str


DIAGNOSES: tuple[Diagnosis, ...] = (
    Diagnosis(
        code="E11",
        label="Type 2 diabetes mellitus",
        short="T2DM",
        aliases=("T2DM", "DM2", "Type 2 DM", "NIDDM"),
        note_templates=(
            "Known case of {short} since {year}.",
            "{short}, {years} years duration, on oral hypoglycemics.",
            "Established {short} with poor glycemic control.",
            "Patient with {short}, last HbA1c {a1c}.",
            "Type 2 diabetes mellitus, known case of {short}.",
        ),
        clinical_templates=(
            "Polyuria and polydipsia for {days} days, last HbA1c {a1c}.",
            "Random glucose {rbs} mg/dL, presenting with fatigue and blurred vision.",
            "HbA1c {a1c}, on metformin, review in clinic.",
            "Increased thirst and hunger, weight loss, HbA1c {a1c}.",
            "Fasting glucose {fpg} mg/dL, glycosuria noted on urine dipstick.",
            "Peripheral neuropathy of the feet with poor glycaemic control.",
            "Recurrent skin infections, last HbA1c {a1c}.",
            "Longstanding raised HbA1c {a1c}, diet advice given.",
        ),
        findings=(
            "polyuria",
            "polydipsia",
            "nocturia",
            "glycosuria",
            "HbA1c {a1c}",
            "metformin",
            "impaired glucose tolerance",
            "poor glycaemic control",
        ),
        typical_tests=("HbA1c", "Fasting Glucose", "Lipid Profile", "Serum Creatinine"),
        excluded_tests=("MRI Brain", "CT Chest", "Echocardiography"),
        claim_text="T2DM, known case",
    ),
    Diagnosis(
        code="I10",
        label="Essential (primary) hypertension",
        short="HTN",
        aliases=("HTN", "Essential HTN", "High BP", "Hypertension"),
        note_templates=(
            "Known case of {short} for {years} years.",
            "{short}, controlled on antihypertensives.",
            "Essential hypertension, stable.",
            "Chronic {short} with good medication adherence.",
            "Known case of {short}, last BP {bp}.",
        ),
        clinical_templates=(
            "BP {bp} on review, asymptomatic.",
            "Headache and mild dizziness, BP {bp}.",
            "On antihypertensive therapy, run of clinic readings around {bp}.",
            "Loin ache, no red flags, BP {bp}, potassium {potassium}.",
            "Asymptomatic elevated readings, BP {bp}, renal function stable.",
            "Poor medication adherence, BP {bp}, counselling given.",
            "Chronic raised blood pressure {bp}, no end-organ damage.",
            "Chest pain free, blood pressure {bp}, review in {days} days.",
        ),
        findings=(
            "raised blood pressure",
            "BP {bp}",
            "on antihypertensives",
            "asymptomatic",
            "no end-organ damage",
            "amlodipine",
            "headache",
            "dizziness",
        ),
        typical_tests=(
            "Complete Blood Count",
            "Serum Creatinine",
            "Lipid Profile",
            "Serum Potassium",
        ),
        excluded_tests=("MRI Brain", "CT Abdomen", "HbA1c"),
        claim_text="Essential hypertension",
    ),
    Diagnosis(
        code="J20",
        label="Acute bronchitis",
        short="Bronchitis",
        aliases=("Acute Bronchitis", "Chest Infection", "Cough", "URTI"),
        note_templates=(
            "Acute {short}, {days} days duration.",
            "Presented with productive cough, likely {short}.",
            "Known case of {short}.",
            "Chest infection ({short}) with fever.",
            "Acute bronchitis with wheeze.",
        ),
        clinical_templates=(
            "Productive cough with fever {temp}C for {days} days, chest clear.",
            "Cough with yellow sputum and chest discomfort, CRP {crp}.",
            "Upper respiratory tract infection, chest X-ray unremarkable.",
            "Cough and sore throat for {days} days, no wheeze on auscultation.",
            "Acute chest infection with purulent sputum, no consolidation.",
            "Cough worse at night, temperature {temp}C, rales at bases.",
            "Self-limiting viral illness with cough and low-grade pyrexia.",
        ),
        findings=(
            "productive cough",
            "chest infection",
            "purulent sputum",
            "fever",
            "chest clear",
            "no consolidation",
            "upper respiratory tract infection",
            "sore throat",
        ),
        typical_tests=("Complete Blood Count", "Chest X-Ray", "C-Reactive Protein"),
        excluded_tests=("HbA1c", "Lipid Profile", "MRI Brain", "CT Chest"),
        claim_text="Acute bronchitis",
    ),
    Diagnosis(
        code="D50",
        label="Iron deficiency anaemia",
        short="Iron Deficiency Anaemia",
        aliases=("Iron Deficiency Anemia", "IDA", "Microcytic Anemia", "Low Hb"),
        note_templates=(
            "Known case of {short}.",
            "{short}, secondary to menorrhagia.",
            "Iron deficiency anaemia, on oral iron.",
            "Microcytic anaemia for investigation.",
            "Known case of {short}, low ferritin.",
        ),
        clinical_templates=(
            "Pallor and fatigue, haemoglobin {hb} g/dL, ferritin {ferritin} ng/mL.",
            "Menorrhagia with tiredness, microcytic picture on the blood film.",
            "Iron studies show low ferritin {ferritin} ng/mL and raised TIBC.",
            "Breathlessness on exertion, Hb {hb} g/dL, low MCV.",
            "Poor dietary intake, Hb {hb} g/dL, started on oral iron.",
            "Heavy periods with light-headedness, Hb {hb} g/dL.",
            "Coarse hair and brittle nails, low ferritin {ferritin} ng/mL.",
        ),
        findings=(
            "pallor",
            "fatigue",
            "microcytic",
            "low MCV",
            "menorrhagia",
            "Hb {hb} g/dL",
            "ferritin {ferritin} ng/mL",
            "on oral iron",
        ),
        typical_tests=("Complete Blood Count", "Serum Ferritin", "Serum Iron", "TIBC"),
        excluded_tests=("HbA1c", "MRI Brain", "Echocardiography"),
        claim_text="Iron deficiency anaemia",
    ),
    Diagnosis(
        code="J45",
        label="Asthma",
        short="Asthma",
        aliases=("Asthma", "Bronchial Asthma", "Reactive Airway Disease"),
        note_templates=(
            "Known case of {short}, uses inhalers PRN.",
            "{short}, {years} years, recurrent wheeze.",
            "Asthma exacerbation.",
            "Known case of {short}, frequent SABA use.",
            "Chronic asthma with poor control.",
        ),
        clinical_templates=(
            "Recurrent wheeze and chest tightness, relieved by reliever inhaler.",
            "Nocturnal cough and wheeze for {days} days, peak flow {pef}.",
            "Exacerbation with audible wheeze and reduced air entry, on SABA.",
            "Exercise-induced wheeze and breathlessness, inhaler used PRN.",
            "Chronic cough and wheeze, spirometry shows reversible obstruction.",
            "Chest tightness with wheeze on auscultation, good inhaler technique.",
            "Night waking with wheeze {days} days, inhalers stepped up.",
        ),
        findings=(
            "recurrent wheeze",
            "chest tightness",
            "nocturnal cough",
            "reliever inhaler",
            "SABA",
            "reversible obstruction",
            "expiratory wheeze",
            "peak flow {pef}",
        ),
        typical_tests=("Complete Blood Count", "Pulmonary Function Test", "Chest X-Ray"),
        excluded_tests=("HbA1c", "MRI Brain", "Serum Creatinine"),
        claim_text="Bronchial asthma",
    ),
    Diagnosis(
        code="N39",
        label="Urinary tract infection",
        short="UTI",
        aliases=("UTI", "Urinary Tract Infection", "Cystitis"),
        note_templates=(
            "Acute {short}, {days} days of dysuria.",
            "Known case of {short}, recurrent.",
            "Lower urinary tract infection.",
            "UTI with frequency and urgency.",
            "Acute cystitis.",
        ),
        clinical_templates=(
            "Burning on micturition and frequency for {days} days.",
            "Dysuria, suprapubic discomfort, urine culture sent.",
            "Cloudy urine with nitrites positive on dipstick.",
            "Urinary urgency, nocturia, afebrile.",
            "Lower abdominal pain with dysuria, no fever.",
            "Recurrent urinary symptoms, urine culture {culture}.",
            "Loin pain with fever {temp}C, pyuria on urinalysis.",
        ),
        findings=(
            "dysuria",
            "micturition",
            "urinary frequency",
            "urinary urgency",
            "suprapubic tenderness",
            "nitrites positive",
            "pyuria",
            "cloudy urine",
        ),
        typical_tests=("Urinalysis", "Urine Culture", "Complete Blood Count"),
        excluded_tests=("HbA1c", "MRI Brain", "Lipid Profile", "Echocardiography"),
        claim_text="Urinary tract infection",
    ),
    Diagnosis(
        code="K29",
        label="Gastritis",
        short="Gastritis",
        aliases=("Gastritis", "Chronic Gastritis", "GERD", "Acid Reflux"),
        note_templates=(
            "Known case of {short}, on PPI.",
            "{short} with epigastric pain.",
            "Chronic gastritis, H pylori positive.",
            "Gastritis, on antacid therapy.",
            "Known case of {short}.",
        ),
        clinical_templates=(
            "Epigastric burning and acid reflux after meals.",
            "Epigastric pain relieved by food, on PPI therapy.",
            "Dyspepsia with post-prandial fullness, no alarm features.",
            "Burning upper abdomen, worse on an empty stomach.",
            "H pylori stool antigen positive, on acid suppression.",
            "Recurrent heartburn, weight loss, endoscopy advised.",
            "Upper abdominal discomfort, nausea, antacid given.",
        ),
        findings=(
            "epigastric pain",
            "acid reflux",
            "heartburn",
            "dyspepsia",
            "on PPI",
            "post-prandial fullness",
            "h pylori positive",
            "upper abdominal discomfort",
        ),
        typical_tests=("Complete Blood Count", "H. Pylori Stool Antigen", "Liver Function Test"),
        excluded_tests=("HbA1c", "MRI Brain", "Serum Ferritin", "Echocardiography"),
        claim_text="Chronic gastritis",
    ),
    Diagnosis(
        code="M54",
        label="Low back pain",
        short="Low Back Pain",
        aliases=("LBP", "Low Back Pain", "Lumbar Strain", "Lumbago"),
        note_templates=(
            "{short}, {days} days, no red flags.",
            "Mechanical {short}.",
            "Known case of {short}, heavy lifting injury.",
            "Acute lumbar strain.",
            "Chronic non-specific low back pain.",
        ),
        clinical_templates=(
            "Lumbar pain for {days} days after lifting, no radicular symptoms.",
            "Mechanical lower back pain, no red flags, ESR {esr}.",
            "Tenderness over the lumbar spine, normal neurology.",
            "Non-specific spinal pain, improving with physiotherapy.",
            "Lumbar strain, no bowel or bladder symptoms.",
            "Recurrent mechanical back pain, range of movement limited.",
            "Back pain on bending, no night pain, no systemic symptoms.",
        ),
        findings=(
            "lumbar pain",
            "lower back pain",
            "no red flags",
            "mechanical",
            "lumbar tenderness",
            "no radicular symptoms",
            "physiotherapy",
            "reduced range of movement",
        ),
        typical_tests=("Complete Blood Count", "Serum Creatinine", "ESR"),
        excluded_tests=("HbA1c", "Lipid Profile", "Urinalysis"),
        claim_text="Low back pain",
    ),
    Diagnosis(
        code="E78",
        label="Disorders of lipoprotein metabolism",
        short="Dyslipidaemia",
        aliases=("Dyslipidemia", "Hyperlipidemia", "High Cholesterol", "Dyslipidaemia"),
        note_templates=(
            "Known case of {short}.",
            "{short}, on statin therapy.",
            "Hyperlipidaemia, LDL {ldl} mmol/L.",
            "Dyslipidemia, family history of CAD.",
            "Known case of {short}, poor diet.",
        ),
        clinical_templates=(
            "LDL {ldl} mmol/L, on statin therapy with good adherence.",
            "Raised total cholesterol and triglycerides, dietary advice given.",
            "Family history of premature cardiovascular disease, lipids abnormal.",
            "LDL {ldl} mmol/L, review in {days} days with repeat profile.",
            "Abnormal lipid profile on screening, no cardiovascular symptoms.",
            "Statin intolerance reported, lipids remain above target.",
            "Poor diet with raised cholesterol, lifestyle counselling given.",
        ),
        findings=(
            "raised cholesterol",
            "LDL {ldl} mmol/L",
            "on statin",
            "abnormal lipid profile",
            "raised triglycerides",
            "family history of cardiovascular disease",
            "dietary advice",
            "repeat profile",
        ),
        typical_tests=("Lipid Profile", "Liver Function Test", "Complete Blood Count"),
        excluded_tests=("MRI Brain", "CT Chest", "Chest X-Ray"),
        claim_text="Dyslipidaemia",
    ),
    Diagnosis(
        code="F41",
        label="Anxiety disorders",
        short="Anxiety",
        aliases=("Anxiety", "Anxiety Disorder", "GAD", "Generalized Anxiety"),
        note_templates=(
            "Known case of {short}, on medication.",
            "{short} symptoms, poor sleep.",
            "Generalised anxiety disorder.",
            "Anxiety, {years} years duration.",
            "Known case of {short}, panic attacks.",
        ),
        clinical_templates=(
            "Persistent worry and restlessness for {days} days, sleep disturbed.",
            "Panic attacks with palpitations and shortness of breath.",
            "Low mood with anxiety, difficulty concentrating.",
            "Insomnia with racing thoughts, anxiety questionnaire elevated.",
            "Somatic complaints with no organic cause, anxious appearance.",
            "Tremor and agitation, on anxiolytic therapy.",
            "Work-related stress with poor sleep and irritability.",
        ),
        findings=(
            "persistent worry",
            "restlessness",
            "panic attacks",
            "palpitations",
            "difficulty concentrating",
            "insomnia",
            "racing thoughts",
            "anxious appearance",
        ),
        typical_tests=("Complete Blood Count", "Serum Creatinine", "TSH"),
        excluded_tests=("MRI Brain", "CT Chest", "Echocardiography", "HbA1c"),
        claim_text="Anxiety disorder",
    ),
)

DIAGNOSES_BY_CODE: dict[str, Diagnosis] = {d.code: d for d in DIAGNOSES}


# --- Generic clinical frames ------------------------------------------------
#
# The second attempt at making the ICD-10 task non-trivial.
#
# The first attempt (shared findings + comorbidity) was not enough,
# because the *class-specific template* still carried the whole signal.
# Every diagnosis had 7 templates, and every template was written in
# vocabulary unique to that diagnosis -- "Cloudy urine with nitrites
# positive on dipstick" for UTI, "Pallor and fatigue, haemoglobin
# {hb} g/dL" for anaemia. A note is 8-15 tokens long, so if 10 of
# those tokens are class-unique, TF-IDF classifies it perfectly and
# the benchmark measures nothing. Adding one shared symptom to a note
# whose other 12 tokens are unique changes nothing.
#
# The fix follows how real notes are actually written: a **frame**
# that is the same for every patient, carrying most of the text, with
# the class-specific evidence in one slot inside it. The frame
# supplies structure and the shared vocabulary; the slot supplies the
# signal.
#
#   "Patient presents with {complaint}. History of {history}."
#   "Examination: {exam}. {finding}."
#   "Investigations: {tests}. Plan: {plan}."
#
# The complaint, history and exam are drawn from pools that *span*
# classes, so the same words appear under many labels. Only
# ``{finding}`` -- the class-specific evidence -- is discriminative,
# and a note carries one or two of those.
#
# The trade-off, stated plainly: this makes the task hard enough that
# TF-IDF lands around 0.7-0.9 macro-F1 instead of a perfect 1.0. It
# also means a note can be genuinely ambiguous if the class-specific
# finding is missing, which is why the generator always includes at
# least one.

GENERIC_FRAMES: tuple[str, ...] = (
    "Patient presents with {complaint} for {days} days. {signal}.",
    "Attends clinic with {complaint}. Background of {history}. {signal}.",
    "Seen in clinic, main complaint {complaint}. Past history {history}. {signal}.",
    "Referral for {complaint}. On examination {exam}. {signal}.",
    "Follow-up appointment. Presenting with {complaint}. {signal}.",
    "Consultation: {complaint}. History {history}, examination {exam}. {signal}.",
    "New presentation of {complaint}. {signal}. Plan: {plan}.",
    "{complaint} noted on review. Investigations: {tests}. {signal}.",
)

# Presenting complaints that span several diagnoses. A complaint is a
# *symptom*, and symptoms do not belong to one disease.
SHARED_COMPLAINTS: tuple[str, ...] = (
    "generalised fatigue",
    "episodic fatigue",
    "persistent cough",
    "abdominal discomfort",
    "chest discomfort",
    "breathlessness",
    "dizziness",
    "reduced exercise tolerance",
    "poor sleep",
    "irritability",
    "aching lower back",
    "urinary symptoms",
    "thirst and increased fluid intake",
    "recurrent infections",
    "palpitations",
)

# Past-history entries that span several diagnoses.
#
# These must be *history*, not diagnoses. "Hypertension" or "type 2
# diabetes mellitus" in this slot would print the label on the page
# and make the note trivially classifiable -- the exact leak this
# generator already fixed twice. So the pool describes the patient's
# background in ways that do not name a condition.
SHARED_HISTORIES: tuple[str, ...] = (
    "no significant past history",
    "raised blood pressure",
    "abnormal blood glucose",
    "raised cholesterol",
    "irritable bowel syndrome",
    "previous anaemia",
    "smoker",
    "hay fever",
    "seasonal allergies",
    "recent travel abroad",
    "poor sleep",
    "osteoarthritis",
)

# Examination findings that span several diagnoses.
SHARED_EXAMS: tuple[str, ...] = (
    "observations stable",
    "afebrile",
    "chest clear on auscultation",
    "no abdominal tenderness",
    "mild pallor",
    "restless but otherwise well",
    "no focal neurological deficit",
    "no red flags",
    "urine cloudy",
    "appears anxious",
)

# Investigation panels, named generically enough to appear under many
# diagnoses but specific enough to be meaningful.
GENERIC_TEST_PANELS: tuple[str, ...] = (
    "full blood count and biochemistry",
    "blood glucose and renal function",
    "C-reactive protein and full blood count",
    "thyroid function and liver profile",
    "urinalysis and urine culture",
    "lipid profile and HbA1c",
    "serum electrolytes and calcium",
    "coagulation screen and iron studies",
)

# Management actions that span several diagnoses.
SHARED_PLANS: tuple[str, ...] = (
    "review in clinic",
    "continue current medication",
    "lifestyle advice given",
    "bloods repeated at 3 months",
    "referral to specialist",
    "symptomatic treatment",
    "safety-netting advice given",
    "follow up with GP",
)

# How many class-specific findings a note carries. One is enough to
# classify; two is what real notes look like.
CLASS_SIGNAL_MIN = 1
CLASS_SIGNAL_MAX = 3


# --- Shared and comorbid findings -------------------------------------------
#
# Why this exists
# ---------------
# Every diagnosis above has its own vocabulary, and the vocabularies are
# almost **disjoint**. That made the ICD-10 benchmark trivial: a TF-IDF
# classifier scored a perfect macro-F1 because a single token
# ("polyuria" -> diabetes, "dysuria" -> UTI) identified the class.
#
# A benchmark where one keyword solves the task measures nothing. It
# also makes the three-way comparison the project exists to run
# (TF-IDF vs embeddings vs LLM) meaningless -- all three score 1.0 and
# you learn nothing about where each approach breaks.
#
# Real clinical notes do not have disjoint vocabularies. "Fatigue"
# appears in anaemia, diabetes, hypothyroidism and anxiety. "Fever"
# appears in UTI, bronchitis and anything infective. "Nocturia" appears
# in diabetes and UTI. "Chest tightness" appears in asthma and anxiety.
# "Headache" appears in hypertension and anxiety. And a large fraction
# of real patients have more than one condition -- hypertension *and*
# type 2 diabetes is the single most common pairing in primary care.
#
# So the notes now need to look like that:
#
# * **Shared findings** -- symptoms that appear in several classes, so
#   a single token no longer determines the label.
# * **Comorbidity** -- a configurable fraction of notes carry a second
#   diagnosis's findings, which is what forces a *model* to weigh
#   evidence rather than pattern-match a keyword.
#
# The right amount of overlap is a judgement call, and it is worth
# stating the trade-off: too little and every classifier scores ~1.0
# (uninformative); too much and the labels become genuinely
# ambiguous, because a note with equal evidence for two classes has no
# correct answer. We aim for the middle: hard enough that TF-IDF drops
# to roughly 0.75-0.90 macro-F1, and the headroom for embeddings and
# an LLM to show itself.

# Symptoms that show up in several different diagnoses. Each entry is
# (finding, codes that may present with it).
SHARED_FINDINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fatigue", ("E11", "D50", "E78", "F41", "M54")),
    ("generalised weakness", ("D50", "E11", "F41", "M54")),
    ("headache", ("I10", "F41", "J20")),
    ("dizziness", ("I10", "F41", "D50")),
    ("nocturia", ("E11", "N39")),
    ("shortness of breath on exertion", ("D50", "I10", "J45", "F41")),
    ("chest tightness", ("J45", "F41")),
    ("cough", ("J20", "J45", "N39")),
    ("fever", ("J20", "N39")),
    ("weight loss", ("E11", "K29", "D50")),
    ("poor appetite", ("K29", "F41", "D50")),
    ("poor sleep", ("F41", "J45", "I10")),
    ("anxiety", ("F41", "J45", "I10")),
    ("raised inflammatory markers", ("J20", "M54", "N39")),
    ("poor glycaemic control", ("E11", "I10")),
    ("elevated blood pressure", ("I10", "E78", "F41")),
    ("abnormal bloods", ("D50", "E11", "E78")),
    ("recent viral illness", ("J20", "J45", "N39")),
)

# A second diagnosis present in the same note. Ordered by how common
# each pairing is in real primary care.
COMORBID_PAIRS: tuple[tuple[str, str], ...] = (
    ("E11", "I10"),
    ("E11", "E78"),
    ("I10", "E78"),
    ("D50", "E11"),
    ("F41", "I10"),
    ("J45", "F41"),
    ("M54", "F41"),
    ("K29", "F41"),
    ("N39", "E11"),
    ("J20", "M54"),
)


# --- Lab test catalog -------------------------------------------------------


def format_value(value: float, unit: str) -> str:
    """Format a lab value the way a lab sheet prints it.

    This is the single source of truth for how a value looks on the page.
    Both the generator (which writes the ground truth) and the renderer
    (which draws the page) call it, so the truth can never disagree with
    the document -- which is the whole point of a synthetic dataset.

    * A test with **no unit** is qualitative: ``0`` means "Negative".
    * A whole number prints without a decimal: ``83``, not ``83.0``.
    * Otherwise we keep the significant digits: ``13.4``.
    """
    if unit == "":
        return "Negative" if value == 0 else str(value)
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:g}"


@dataclass(frozen=True)
class LabTest:
    """A lab test with its unit, normal range, and how to generate a value."""

    name: str
    code: str
    unit: str
    low: float
    high: float
    # Decimal places used when formatting the value.
    precision: int = 1
    # Abbreviated labels seen on real lab sheets.
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def flag_for(self, value: float) -> str:
        """Return the H/L/N flag for a value, with critical-range detection.

        The critical range is *not* a blanket multiplier. It is looked
        up from the policy's critical-value table (:data:`CRITICAL_RULES`),
        because "critical" is a clinical judgement, not a statistical
        one:

        * A blanket ``< low * 0.5`` rule stamped CRIT on a serum
          creatinine of 0.15 mg/dL -- which is a perfectly ordinary
          low-normal value -- because creatinine has no lower critical
          limit. Low creatinine is not an emergency; it just means the
          patient is small.
        * A blanket ``> high * 2`` rule stamped CRIT on a ferritin of
          600 ng/mL, which is odd but not a same-hour emergency.

        A test with **no** policy rule never gets a CRIT flag; it gets
        H or L, which is what a real lab sheet prints.

        So the sheet's flag and the insurer's critical list are
        consistent by construction, and the validation layer does not
        have to guess which meaning of "critical" applies.
        """
        rule = CRITICAL_RULES_BY_TEST.get(self.name)
        if rule is not None:
            if rule.above is not None and value > rule.above:
                return "CRIT"
            if rule.below is not None and value < rule.below:
                return "CRIT"
        if value > self.high:
            return "H"
        if value < self.low:
            return "L"
        return "N"


LAB_TESTS: tuple[LabTest, ...] = (
    LabTest("HbA1c", "LAB-HBA1C", "%", 4.0, 5.6, 1, ("Hb A1c", "Glycated Haemoglobin", "HBA1C")),
    LabTest("Fasting Glucose", "LAB-FPG", "mg/dL", 70.0, 99.0, 0, ("Glucose Fasting", "FBS")),
    LabTest("Random Glucose", "LAB-RPG", "mg/dL", 70.0, 140.0, 0, ("Glucose Random", "RBS")),
    LabTest(
        "Complete Blood Count",
        "LAB-CBC",
        "g/dL",
        12.0,
        16.0,
        1,
        ("CBC", "Haemoglobin", "Hemoglobin", "Hb"),
    ),
    LabTest("Lipid Profile", "LAB-LIPID", "mmol/L", 0.0, 5.2, 2, ("Lipids", "Lipid Panel", "LDL")),
    LabTest("Serum Creatinine", "LAB-SCR", "mg/dL", 0.6, 1.2, 2, ("Creatinine", "Cr")),
    LabTest("Serum Urea", "LAB-UREA", "mg/dL", 7.0, 20.0, 1, ("Urea", "BUN")),
    LabTest("Serum Potassium", "LAB-K", "mmol/L", 3.5, 5.1, 1, ("Potassium", "K+")),
    LabTest("Serum Sodium", "LAB-NA", "mmol/L", 135.0, 145.0, 1, ("Sodium", "Na+")),
    LabTest("TSH", "LAB-TSH", "mIU/L", 0.4, 4.2, 2, ("Thyroid Stimulating Hormone", "TSH Level")),
    LabTest("C-Reactive Protein", "LAB-CRP", "mg/L", 0.0, 5.0, 1, ("CRP", "C Reactive Protein")),
    LabTest(
        "ESR", "LAB-ESR", "mm/hr", 0.0, 20.0, 0, ("Erythrocyte Sedimentation Rate", "Sed Rate")
    ),
    LabTest("Serum Ferritin", "LAB-FERR", "ng/mL", 20.0, 250.0, 1, ("Ferritin", "Iron Stores")),
    LabTest("Serum Iron", "LAB-FE", "ug/dL", 60.0, 170.0, 0, ("Iron", "Fe")),
    LabTest("TIBC", "LAB-TIBC", "ug/dL", 250.0, 450.0, 0, ("Total Iron Binding Capacity",)),
    LabTest(
        "Liver Function Test", "LAB-LFT", "U/L", 7.0, 56.0, 1, ("LFT", "Liver Enzymes", "SGPT")
    ),
    LabTest(
        "H. Pylori Stool Antigen",
        "LAB-HPY",
        "",
        0.0,
        0.0,
        0,
        ("H Pylori Stool Antigen", "H. Pylori Antigen", "H Pylori", "Helicobacter Pylori"),
    ),
    LabTest("Urinalysis", "LAB-UA", "", 0.0, 0.0, 0, ("Urine Routine", "Urine R/E", "UA")),
    LabTest(
        "Urine Culture", "LAB-UCU", "CFU/mL", 0.0, 100000.0, 0, ("Urine Culture", "Urine MC/S")
    ),
    LabTest("Chest X-Ray", "LAB-CXR", "", 0.0, 0.0, 0, ("CXR", "Chest Radiograph", "X-Ray Chest")),
    LabTest(
        "Pulmonary Function Test", "LAB-PFT", "%", 80.0, 100.0, 0, ("Spirometry", "PFT", "FEV1")
    ),
    LabTest("Vitamin D", "LAB-VITD", "ng/mL", 30.0, 100.0, 1, ("25-OH Vitamin D", "Vit D3")),
    LabTest("Vitamin B12", "LAB-B12", "pg/mL", 200.0, 900.0, 0, ("B12", "Cobalamin")),
)

LAB_TESTS_BY_NAME: dict[str, LabTest] = {t.name: t for t in LAB_TESTS}

# Tests that are pure imaging / non-numeric but still appear on lab sheets.
NON_NUMERIC_TESTS = {"Urinalysis", "Urine Culture", "Chest X-Ray"}


# --- Critical value rules (FR8) ---------------------------------------------


@dataclass(frozen=True)
class CriticalRule:
    """A rule that forces a document into human review."""

    test: str
    unit: str
    below: float | None = None
    above: float | None = None
    reason: str = ""


CRITICAL_RULES: tuple[CriticalRule, ...] = (
    CriticalRule("Fasting Glucose", "mg/dL", below=40.0, above=400.0, reason="critical glucose"),
    CriticalRule("Random Glucose", "mg/dL", below=40.0, above=400.0, reason="critical glucose"),
    CriticalRule("Serum Potassium", "mmol/L", below=2.8, above=6.2, reason="critical potassium"),
    CriticalRule("Serum Sodium", "mmol/L", below=125.0, above=155.0, reason="critical sodium"),
    CriticalRule("Serum Creatinine", "mg/dL", above=5.0, reason="critical creatinine"),
    CriticalRule("HbA1c", "%", above=14.0, reason="critical HbA1c"),
)

CRITICAL_RULES_BY_TEST: dict[str, CriticalRule] = {r.test: r for r in CRITICAL_RULES}


# --- Providers ---------------------------------------------------------------

PROVIDERS: tuple[str, ...] = (
    "Al Noor Medical Center",
    "Sunrise Family Clinic",
    "Emirates Health Centre",
    "Crescent Specialist Hospital",
    "Delta Primary Care",
    "Marina Medical Centre",
    "Green Valley Clinic",
    "Horizon Diagnostics Lab",
)

# --- ICD-10 code table (full descriptions for the ICD module) ----------------

ICD_DESCRIPTIONS: dict[str, str] = {
    "E11": "Type 2 diabetes mellitus",
    "I10": "Essential (primary) hypertension",
    "J20": "Acute bronchitis",
    "D50": "Iron deficiency anaemia",
    "J45": "Asthma",
    "N39": "Urinary tract infection",
    "K29": "Gastritis",
    "M54": "Low back pain",
    "E78": "Disorders of lipoprotein metabolism and other lipoproteinaemias",
    "F41": "Anxiety disorders",
}
