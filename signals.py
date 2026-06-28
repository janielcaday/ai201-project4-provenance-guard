import os
import re
import math

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

_groq_client = None


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    return _groq_client


def compute_ttr(text: str) -> float:
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    if len(words) < 10:
        return 0.5
    ttr = len(set(words)) / len(words)
    # Monotonic: dense, vocabulary-rich text (high TTR) leans AI; lots of
    # word repetition (low TTR) leans human. The old inverted-U peaked at 0.6,
    # but real short passages all sit at TTR 0.85-0.90, which that curve crushed
    # to ~0 and made TTR pure noise. Map linearly: ttr<=0.4 -> 0.0, ttr>=0.9 -> 1.0.
    score = max(0.0, min(1.0, (ttr - 0.4) / 0.5))
    return round(score, 4)


def compute_sentence_length_variance(text: str) -> float:
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    if len(sentences) < 3:
        return 0.5
    lengths = [len(s.split()) for s in sentences]
    mean = sum(lengths) / len(lengths)
    std_dev = math.sqrt(sum((l - mean) ** 2 for l in lengths) / len(lengths))
    # Low std_dev = AI (uniform), high = human (varied)
    # Score 1.0 at std=0, 0.0 at std>=12. Real human/AI short-text std clusters
    # in 4-12; the old /20 divisor compressed everything into 0.65-0.76 and
    # killed the signal's discriminating power.
    score = max(0.0, 1.0 - std_dev / 12.0)
    return round(score, 4)


def compute_punctuation_density(text: str) -> float:
    complex_count = len(re.findall(r'[—;:]', text))
    casual_count = len(re.findall(r'[!?()]', text))
    total = complex_count + casual_count
    if total == 0:
        return 0.5
    # High complex ratio = AI
    score = complex_count / total
    return round(score, 4)


def compute_llm_score(text: str) -> float:
    """Call Groq to score text as 0 (human) to 1 (AI-generated)."""
    system_prompt = (
        "You are an AI-detection classifier. Given a passage, output a single "
        "decimal number between 0.0 and 1.0 and nothing else.\n"
        "0.0 = clearly human-written; 1.0 = clearly AI-generated.\n"
        "Use the FULL range and commit to confident scores at the extremes:\n"
        "  0.0-0.2  Clearly human: personal voice, casual/idiosyncratic phrasing, "
        "opinions, typos, slang, uneven rhythm.\n"
        "  0.3-0.6  Ambiguous: formal or academic human writing, or AI text that "
        "has been edited to read more naturally.\n"
        "  0.8-1.0  Clearly AI: generic, evenly hedged, filler transitions "
        "('it is important to note', 'furthermore', 'stakeholders'), uniform "
        "sentence structure, no personal stake.\n"
        "Reserve the 0.3-0.6 band for genuinely mixed cases only. "
        "No explanation, no units, just the number."
    )
    user_prompt = f"Passage:\n\n{text}\n\nScore:"

    try:
        response = _get_groq_client().chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=10,
        )
        raw = response.choices[0].message.content.strip()
        match = re.search(r'\d*\.?\d+', raw)
        if not match:
            return 0.5
        score = float(match.group())
        return round(max(0.0, min(1.0, score)), 4)
    except Exception:
        return 0.5


def compute_confidence(llm_score: float, stylometric_score: float) -> float:
    """Weighted sum: 70% LLM + 30% stylometric.

    The LLM is the stronger, holistic semantic signal. Stylometric heuristics
    are noisy on short passages, so they act as a supporting tie-breaker rather
    than an equal vote — otherwise their noise caps an otherwise-confident
    verdict below the 0.80 'likely_ai' threshold.
    """
    return round(0.70 * llm_score + 0.30 * stylometric_score, 4)


def compute_stylometric_score(text: str) -> dict:
    ttr = compute_ttr(text)
    slv = compute_sentence_length_variance(text)
    pd = compute_punctuation_density(text)

    # Punctuation (clearest tell) and sentence-length variance carry the weight;
    # TTR barely discriminates short text, so it is demoted to a light nudge.
    combined = round(0.20 * ttr + 0.40 * slv + 0.40 * pd, 4)

    return {
        "stylometric_score": combined,
        "sub_scores": {
            "ttr_score": ttr,
            "sentence_length_variance_score": slv,
            "punctuation_density_score": pd,
        },
    }
