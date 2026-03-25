import re


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.lower()


# -------------------------------------------------
# WBC SPECIAL PARSER (VERY ROBUST)
# -------------------------------------------------
def extract_wbc_from_line(text: str):
    if not text:
        return None

    t = text.lower()

    m = re.search(
        r"(total\s*wbc|wbc\s*count|white\s*blood\s*cell|leucocyte)",
        t,
    )

    if not m:
        return None

    segment = t[m.end(): m.end() + 350]

    # Prefer value before range
    range_match = re.search(r"\d{3,6}\s*-\s*\d{3,6}", segment)

    if range_match:
        before_range = segment[: range_match.start()]
        nums = re.findall(r"\b\d{3,6}\b", before_range)

        for num in nums:
            val = int(num)
            if 3000 <= val <= 20000:
                return num

    # fallback
    nums = re.findall(r"\b\d{4,5}\b", segment)
    for num in nums:
        val = int(num)
        if 3000 <= val <= 20000:
            return num

    return None


def extract_after_keyword(text, patterns):
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue

        segment = text[match.end(): match.end() + 60]
        segment = re.sub(r"\d+\s*-\s*\d+", " ", segment)

        num_match = re.search(r"\d+(?:\.\d+)?", segment)
        if num_match:
            return num_match.group()

    return None


def extract_parameters(text: str):
    text = normalize_text(text)

    params = {
        "Hemoglobin": None,
        "WBC": None,
        "RBC": None,
        "Platelets": None,
        "Glucose": None,
        "Creatinine": None,
    }

    params["Hemoglobin"] = extract_after_keyword(
        text, [r"hemoglobin", r"\bhb\b"]
    )

    params["WBC"] = extract_wbc_from_line(text)

    params["RBC"] = extract_after_keyword(
        text,
        [r"total\s*rbc", r"rbc\s*count", r"\brbc\b"],
    )

    params["Platelets"] = extract_after_keyword(
        text,
        [r"platelet\s*count", r"platelet"],
    )

    params["Glucose"] = extract_after_keyword(
        text,
        [r"glucose", r"blood\s*sugar"],
    )

    params["Creatinine"] = extract_after_keyword(
        text,
        [r"creatinine"],
    )

    return params