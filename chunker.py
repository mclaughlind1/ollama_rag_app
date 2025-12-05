import re

def simple_chunk_text(text: str, max_tokens=300, overlap_tokens=50):
    """
    Very simple chunker based on words (approximate tokens).
    Returns a list of text chunks.
    """
    words = re.split(r"\s+", text.strip())
    if not words:
        return []
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + max_tokens]
        chunks.append(" ".join(chunk_words))
        i += max_tokens - overlap_tokens
    return chunks
