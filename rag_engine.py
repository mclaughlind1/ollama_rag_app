import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import subprocess
import shlex
import json
import os

# Load local embedding model (sentence-transformers)
EMBED_MODEL = "all-MiniLM-L6-v2"  # local model name
embedder = SentenceTransformer(EMBED_MODEL)

def embed_text(text: str):
    vec = embedder.encode([text], convert_to_numpy=True)[0]
    return vec.astype("float32")

def build_faiss_index(vectors: np.ndarray):
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index

def search_index(index, query: str, texts: list, k=3):
    qv = embed_text(query).reshape(1, -1)
    distances, indices = index.search(qv, k)
    results = []
    for idx in indices[0]:
        try:
            results.append(texts[idx])
        except IndexError:
            continue
    return results

# ---- Ollama invocation helper ----
def run_ollama_prompt(model: str, prompt: str, max_tokens: int = 256):
    """
    Calls `ollama run <model> --prompt '<prompt>'` using subprocess.
    Requires ollama CLI installed and model pulled.
    Returns text output.
    """
    # Use shlex to be safe with spaces
    # We'll feed prompt via stdin to avoid shell escaping issues
    cmd = ["ollama", "run", model, "--quiet"]
    try:
        p = subprocess.run(cmd, input=prompt, text=True, capture_output=True, check=True)
        # Ollama prints model output to stdout; capture and return
        return p.stdout.strip()
    except subprocess.CalledProcessError as e:
        # return stderr for debugging
        return f"[ERROR invoking ollama] {e.stderr.strip()}"

def generate_answer_with_ollama(model_name: str, query: str, context_chunks: list):
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are an assistant. Answer the user's question using ONLY the context provided below. If the answer is not contained in the context, answer: "I don't know — the documents do not include this information."

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""
    return run_ollama_prompt(model_name, prompt, max_tokens=512)
