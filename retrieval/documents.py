import hashlib
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str


def clean_text(text: str) -> str:
    if not text or not text.strip():
        raise ValueError("Input text is empty")
    return " ".join(text.split())


def build_candidate_query(resume_text: str, jd_text: str) -> str:
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)
    return f"Job requirements: {jd_clean}\nCandidate background: {resume_clean}"


def question_to_document(question: dict) -> str:
    tags = ", ".join(question.get("tags") or [])
    return f"{question['text']} [category: {question['category']}, tags: {tags}]"


_STOP_WORDS = {
    "the", "and", "for", "with", "are", "have", "you", "your", "this", "that",
    "from", "they", "will", "would", "could", "should", "what", "where", "who",
    "when", "how", "why", "can", "may", "might", "must", "looking", "ideal",
    "candidate", "experience", "expertise", "knowledge", "skills", "ability",
    "strong", "excellent", "working", "years", "seeking", "required", "preferred"
}

def extract_keywords(text: str) -> set[str]:
    cleaned = clean_text(text).lower()
    tokens = {t.strip(".,!?()[]{}\"';:") for t in cleaned.split()}
    return {t for t in tokens if len(t) > 2 and t not in _STOP_WORDS}


def bank_hash(questions: list[dict]) -> str:
    raw = "|".join(f"{q['question_id']}:{q['text']}" for q in sorted(questions, key=lambda q: q["question_id"]))
    return hashlib.md5(raw.encode("utf-8")).hexdigest()