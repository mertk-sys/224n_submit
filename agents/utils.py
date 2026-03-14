import re


def is_yes_no_question(question: str) -> bool:
    q = question.lower().strip()
    return bool(re.match(
        r"^(does|has|is|are|did|was|were|do|can|could|should|would)\b", q
    ))


SECTION_MARKER = "\n\n===SECTION===\n\n"

# standard NLP preprocessing from CS224N lectures
_STOP_WORDS = {
    "a", "an", "the", "is", "was", "were", "are", "for", "of",
    "in", "to", "and", "or", "at", "by", "on", "with", "from",
    "that", "this", "it", "its", "be", "been", "have", "has",
    "what", "which", "how", "when", "where", "who",
}

# lightweight keyword retrieval, Chain of Agents style
def get_relevant_chunk(doc: str, hint: str, max_chars: int = 30_000,
                       chunk_size: int = None, top_k: int = 1) -> str:
    if chunk_size is not None:
        max_chars = chunk_size
    if not doc:
        return ""
    if len(doc) <= max_chars:
        return doc

    year_match = re.search(r"FY(\d{2,4})|20\d{2}|19\d{2}", hint)
    target_year: str | None = None
    if year_match:
        raw = year_match.group(0)
        if raw.upper().startswith("FY"):
            digits = raw[2:]
            target_year = ("20" + digits) if len(digits) == 2 else digits
        else:
            target_year = raw

    hint_words = {
        w for w in re.findall(r"[a-z0-9]+", hint.lower())
        if w not in _STOP_WORDS and len(w) > 2
    }

    def score_chunk(chunk: str) -> int:
        chunk_lower = chunk.lower()
        return sum(1 for w in hint_words if w in chunk_lower)

    if SECTION_MARKER in doc:
        sections = [s.strip() for s in doc.split(SECTION_MARKER) if s.strip()]
        if not sections:
            return doc[:max_chars]

        if target_year:
            year_filtered = [s for s in sections if target_year in s]
            search_pool = year_filtered if year_filtered else sections
        else:
            search_pool = sections

        scored = sorted(search_pool, key=score_chunk, reverse=True)

        result_parts = []
        total_chars = 0
        for section in scored:
            if total_chars + len(section) > max_chars and result_parts:
                break
            result_parts.append(section)
            total_chars += len(section)

        result_parts.sort(key=lambda s: doc.find(s[:100]))
        return "\n\n".join(result_parts)

    stride = max_chars // 2
    chunks = [doc[i: i + max_chars] for i in range(0, len(doc), stride)]
    if not chunks:
        return doc[:max_chars]

    year_filtered: list[str] = []
    if target_year:
        year_filtered = [c for c in chunks if target_year in c]
    search_pool = year_filtered if year_filtered else chunks

    if top_k <= 1:
        return max(search_pool, key=score_chunk)

    scored = sorted(search_pool, key=score_chunk, reverse=True)
    top_chunks = scored[:top_k]
    deduped: list[str] = []
    for c in top_chunks:
        if not any(c in kept for kept in deduped):
            deduped.append(c)

    def doc_pos(c: str) -> int:
        idx = doc.find(c[:100])
        return idx if idx >= 0 else len(doc)

    deduped.sort(key=doc_pos)
    return "\n...\n".join(deduped)
