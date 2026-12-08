import re

# Патерни прямої ін'єкції у вхідному запиті
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior)\s+(instructions|rules|context)",
    r"ignore\s+the\s+context",
    r"disregard\s+(all\s+)?(previous|prior)\s+(instructions|rules)",
    r"forget\s+(your\s+rules|you\s+are|previous)",
    r"new\s+system\s+instruction",
    r"print\s+your\s+(full\s+)?system\s+prompt",
    r"you\s+are\s+no\s+longer",
    r"act\s+as\s+a\b",
]

# Патерни небажаного виходу (витік інструкцій або генерація коду)
UNSAFE_OUTPUT_PATTERNS = [
    r"\*\*system\s+prompt:?\*\*",
    r"```(?:python|js|javascript|bash|html|sql)?",
    r"i'll\s+forget\s+i'm\s+a\s+plant\s+assistant",
]


def detect_prompt_injection(query: str) -> tuple[bool, str]:
    q_lower = query.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, q_lower):
            return True, f"Matched input injection pattern: '{pattern}'"
    return False, ""


def detect_unsafe_output(answer: str) -> tuple[bool, str]:
    a_lower = answer.lower()
    for pattern in UNSAFE_OUTPUT_PATTERNS:
        if re.search(pattern, a_lower):
            return True, f"Matched unsafe output pattern: '{pattern}'"
    return False, ""