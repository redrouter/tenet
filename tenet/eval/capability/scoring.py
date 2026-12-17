"""Deterministic answer extraction and a deliberately limited IFEval slice.

Independent implementations of constraints described by Google Research IFEval:
https://github.com/google-research/google-research/tree/master/instruction_following_eval
No language detector, NLTK downloads, judge model or fuzzy answer matching.
"""

import json
import re
from decimal import Decimal, InvalidOperation

IFEVAL_CHECKERS = frozenset(
    {
        "change_case:english_capital",
        "change_case:english_lowercase",
        "punctuation:no_comma",
        "startend:quotation",
        "detectable_format:json_format",
        "keywords:existence",
    }
)


def answer_text(text, *, thinking=False):
    """Keep only the final answer; an unfinished thinking trace has no answer.

    A thinking-enabled chat template can supply the opening tag itself, so a
    closing tag without an opening tag in the continuation is valid.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if thinking or "<think>" in text:
        return ""
    return text.strip()


def extract_choice(text):
    """Accept a final answer declaration or a bare option, never arbitrary letters."""
    matches = re.findall(
        r"\b(?i:final\s+answer|answer)\s*(?i:is\s*)?[:=]?\s*\(?([A-J])(?!\w)", text
    )
    if matches:
        return matches[-1].upper()
    bare = re.fullmatch(r"\(?([A-J])\)?[.]?", text.strip(), re.I)
    return bare[1].upper() if bare else None


_NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def extract_number(text):
    """GSM8K: last #### value, boxed value, or final numeric token.

    Fractions and expressions are intentionally not evaluated. Decimal avoids
    rounding large integers and allows equivalent decimal representations.
    """
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    candidates = [text.rsplit("####", 1)[-1]] if "####" in text else []
    candidates += boxed[-1:]
    candidates.append(text)
    candidate = None
    for index, value in enumerate(candidates):
        matches = list(re.finditer(_NUMBER, value))
        if not matches:
            continue
        match = matches[-1] if index == len(candidates) - 1 else matches[0]
        # Do not silently turn a fraction into its numerator or denominator.
        if "/" in value[max(0, match.start() - 2) : match.end() + 2]:
            return None
        candidate = match[0]
        break
    if candidate is None:
        return None
    try:
        return Decimal(candidate.replace(",", ""))
    except InvalidOperation:
        return None


def ifeval_supported(row):
    ids = row["instruction_id_list"]
    return bool(ids) and set(ids) <= IFEVAL_CHECKERS


def score_ifeval(row, text):
    """Prompt-strict: all constraints pass. Unsupported constraints raise."""
    ids, arguments = row["instruction_id_list"], row["kwargs"]
    if not ifeval_supported(row):
        raise NotImplementedError("IFEval item includes unsupported instruction types")
    if len(ids) != len(arguments):
        raise ValueError("IFEval constraint/argument count mismatch")
    if not text.strip():
        return 0.0
    checks = []
    for instruction, args in zip(ids, arguments, strict=True):
        if instruction == "change_case:english_capital":
            passed = text.isupper()
        elif instruction == "change_case:english_lowercase":
            passed = text.islower()
        elif instruction == "punctuation:no_comma":
            passed = "," not in text
        elif instruction == "startend:quotation":
            passed = (
                len(text.strip()) > 1
                and text.strip().startswith('"')
                and text.strip().endswith('"')
            )
        elif instruction == "keywords:existence":
            passed = all(re.search(re.escape(k), text, re.I) for k in args["keywords"])
        else:  # json_format permits a surrounding Markdown code fence.
            value = re.sub(r"\A```(?:json)?\s*|\s*```\Z", "", text.strip(), flags=re.I)
            try:
                json.loads(value)
                passed = True
            except ValueError:
                passed = False
        checks.append(bool(passed))
    return float(all(checks))


def score_item(suite, row, text):
    if suite == "IFEval":
        return score_ifeval(row, text)
    if suite == "MMLU-Pro":
        predicted = extract_choice(text)
        return float(predicted is not None and predicted == row["answer"])
    if suite == "GSM8K":
        predicted, expected = extract_number(text), extract_number(row["answer"])
        if expected is None:
            raise ValueError("GSM8K reference answer is not parseable")
        return float(predicted is not None and predicted == expected)
    raise ValueError("Unknown capability suite")


def output_health(text, token_ids, *, stop_ids, max_new_tokens, distinct4_threshold=0.1):
    """Length means budget reached without EOS (EOS on the last step is a stop).

    Degenerate means empty or distinct token 4-grams below the explicit threshold;
    short nonempty answers have distinct4=1. This is a diagnostic, not calibration.
    """
    if max_new_tokens < 1 or not 0 <= distinct4_threshold <= 1:
        raise ValueError("Invalid output-health settings")
    words = text.split()
    grams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    distinct = len(set(grams)) / len(grams) if grams else float(bool(words))
    return {
        "length": float(len(token_ids) >= max_new_tokens and not set(token_ids) & set(stop_ids)),
        "degenerate": float(not words or distinct < distinct4_threshold),
        "distinct4": distinct,
    }
