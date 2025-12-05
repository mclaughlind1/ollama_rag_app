import os
import json
import hashlib
import numpy as np

CACHE_DIR = "embeddings"
META_FILE = os.path.join(CACHE_DIR, "metadata.json")

os.makedirs(CACHE_DIR, exist_ok=True)

def md5_bytes(content: bytes) -> str:
    return hashlib.md5(content).hexdigest()

def load_metadata():
    if not os.path.exists(META_FILE):
        return {}
    with open(META_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_metadata(meta: dict):
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

def save_embedding(hash_key: str, vector: np.ndarray):
    path = os.path.join(CACHE_DIR, f"{hash_key}.npy")
    np.save(path, vector.astype("float32"))
    return path

def load_embedding_file(path: str):
    return np.load(path)

def embed_documents_if_needed(uploaded_files, embed_func, pdf_loader, chunker):
    """
    uploaded_files: list of Streamlit UploadedFile objects
    embed_func: function(text)->vector
    pdf_loader: function(file_obj)->text
    chunker: function(text)->list[str]
    """
    metadata = load_metadata()
    updated = False

    for uf in uploaded_files:
        # read raw bytes to hash, then reuse bytes for text extraction
        raw = uf.read()
        fhash = md5_bytes(raw)

        if fhash in metadata:
            # already cached
            continue

        # need to process
        fname = uf.name.lower()
        if fname.endswith(".pdf"):
            # pdf_loader expects file-like/bytes - we pass a bytesIO or rely on function reading bytes
            # pdf_loader defined earlier uses file_obj.read() inside; but we've already read bytes: reconstruct
            # simplest: provide a small wrapper that returns text for given bytes
            import io
            blob = io.BytesIO(raw)
            text = pdf_loader(blob)
        else:
            try:
                text = raw.decode("utf-8")
            except:
                text = raw.decode("latin-1", errors="ignore")

        chunks = chunker(text)

        # embed each chunk and save embeddings individually (per chunk)
        embeddings_paths = []
        for i, chunk in enumerate(chunks):
            vec = embed_func(chunk)
            chunk_hash = md5_bytes((f"{fhash}_{i}").encode("utf-8"))
            path = save_embedding(chunk_hash, vec)
            embeddings_paths.append({"path": path, "text": chunk})

        metadata[fhash] = {
            "filename": uf.name,
            "chunks": embeddings_paths
        }
        updated = True

    if updated:
        save_metadata(metadata)

    return metadata

def load_all_vectors_and_texts(metadata):
    """
    Returns: vectors (np.ndarray shape [N, dim]), texts (list[str]), source_files (list[str])
    """
    vecs = []
    texts = []
    sources = []

    for fhash, entry in metadata.items():
        fn = entry.get("filename", "")
        for chunk in entry.get("chunks", []):
            path = chunk["path"]
            text = chunk["text"]
            try:
                v = np.load(path)
            except Exception:
                continue
            vecs.append(v)
            texts.append(text)
            sources.append(fn)
    if len(vecs) == 0:
        return None, None, None
    return np.vstack(vecs).astype("float32"), texts, sources
