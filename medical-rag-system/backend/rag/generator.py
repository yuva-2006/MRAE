import os
from dotenv import load_dotenv

# -------------------------------------------------
# 🔹 Load environment early
# -------------------------------------------------
load_dotenv()

# -------------------------------------------------
# 🔹 Provider flags
# -------------------------------------------------
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))
USE_GROQ = bool(os.getenv("GROQ_API_KEY"))

# Lazy clients
openai_client = None
groq_client = None

# -------------------------------------------------
# 🔹 OpenAI init
# -------------------------------------------------
if USE_OPENAI:
    try:
        from openai import OpenAI

        openai_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        print("✅ OpenAI ready")
    except Exception as e:
        print("⚠️ OpenAI init failed:", e)

# -------------------------------------------------
# 🔹 Groq init
# -------------------------------------------------
if USE_GROQ:
    try:
        from groq import Groq

        groq_client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )
        print("✅ Groq ready")
    except Exception as e:
        print("⚠️ Groq init failed:", e)

# -------------------------------------------------
# 🔹 System prompt
# -------------------------------------------------
SYSTEM_PROMPT = (
    "You are a medical assistant. "
    "Explain lab reports in simple patient-friendly language. "
    "Do NOT diagnose. Be concise and safe."
)


# -------------------------------------------------
# 🔹 Safe number parser
# -------------------------------------------------
def safe_float(val):
    try:
        return float(val)
    except Exception:
        return None


# -------------------------------------------------
# 🧠 Rule-based fallback (NEVER FAILS)
# -------------------------------------------------
def rule_based_explanation(params: dict) -> str:
    lines = []

    hb = safe_float(params.get("Hemoglobin"))
    wbc = safe_float(params.get("WBC"))
    platelets = safe_float(params.get("Platelets"))

    if hb is not None:
        if hb < 13:
            lines.append("Hemoglobin appears slightly low.")
        else:
            lines.append("Hemoglobin is within normal range.")

    if wbc is not None:
        if 4000 <= wbc <= 11000:
            lines.append("WBC count is within normal limits.")
        else:
            lines.append("WBC count is outside normal range.")

    if platelets is not None:
        if 150000 <= platelets <= 450000:
            lines.append("Platelet count looks normal.")
        else:
            lines.append("Platelet count may need attention.")

    if not lines:
        return "Most values appear within normal limits."

    return " ".join(lines)


# -------------------------------------------------
# 🧠 OpenAI call
# -------------------------------------------------
def try_openai(prompt: str) -> str | None:
    if not openai_client:
        return None

    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content

    except Exception as e:
        print("⚠️ OpenAI failed:", e)
        return None


# -------------------------------------------------
# 🧠 Groq call (UPDATED MODEL ✅)
# -------------------------------------------------
def try_groq(prompt: str) -> str | None:
    if not groq_client:
        return None

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content

    except Exception as e:
        print("⚠️ Groq failed:", e)
        return None


# -------------------------------------------------
# 🚀 MAIN ENTRY (SMART FALLBACK)
# -------------------------------------------------
def generate_explanation(report_text: str, parameters: dict) -> str:
    prompt = f"""
You are given a lab report.

Report Text:
{report_text}

Extracted Values:
{parameters}

Explain the results clearly for a patient in simple language.
Mention if values are low, normal, or high.
Do not diagnose.
"""

    # 1️⃣ Try OpenAI
    result = try_openai(prompt)
    if result:
        return result

    # 2️⃣ Try Groq
    result = try_groq(prompt)
    if result:
        return result

    # 3️⃣ Guaranteed fallback
    print("⚠️ Using rule-based fallback")
    return rule_based_explanation(parameters)
