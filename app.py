import streamlit as st
import os
from pdf_loader import extract_text_from_pdf
from chunker import simple_chunk_text
from embedding_cache import embed_documents_if_needed, load_metadata, load_all_vectors_and_texts
from rag_engine import build_faiss_index, search_index, generate_answer_with_ollama, embed_text

st.set_page_config(page_title="RAG — Ollama (Local)", layout="wide")

st.title("📚 Local RAG — Ollama + Sentence-Transformers")
st.markdown("Upload text or PDF FAQs, embed locally, and answer questions using a local Ollama model.")

# Sidebar controls
st.sidebar.header("Upload Documents")
uploaded = st.sidebar.file_uploader("Upload .txt or .pdf files", accept_multiple_files=True, type=["txt", "pdf"])

ollama_model = st.sidebar.text_input("Ollama model name", value="gemma")  # user should set to model they pulled
k = st.sidebar.number_input("Top-k retrieval", min_value=1, max_value=10, value=3)

if st.sidebar.button("Upload & Embed"):
    if not uploaded:
        st.sidebar.warning("Select files first.")
    else:
        st.sidebar.info("Embedding new/changed documents (this may take a moment)...")
        # embed_documents_if_needed expects uploaded files; our pdf_loader expects file-like object, so pass wrapper
        metadata = embed_documents_if_needed(uploaded, embed_func=embed_text, pdf_loader=extract_text_from_pdf, chunker=simple_chunk_text)
        st.sidebar.success("Done embedding. Re-run search below.")

# Load metadata and vectors
metadata = load_metadata()
if not metadata:
    st.info("No documents indexed yet. Use the sidebar to upload files.")
    # display upload widget in main area too
    st.stop()

vecs, texts, sources = load_all_vectors_and_texts(metadata)
if vecs is None:
    st.error("No valid embeddings found in cache.")
    st.stop()

index = build_faiss_index(vecs)

# Main query UI
st.subheader("Ask a question")
query = st.text_input("Enter a question about your uploaded docs")

if st.button("Search and Answer"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving relevant passages..."):
            hits = search_index(index, query, texts, k=k)

        st.subheader("Top retrieved passages")
        for i, h in enumerate(hits, start=1):
            st.markdown(f"**Passage {i}:**")
            st.write(h)

        with st.spinner("Generating answer with Ollama..."):
            answer = generate_answer_with_ollama(ollama_model, query, hits)

        st.subheader("Answer")
        st.write(answer)

# show indexed files
with st.expander("Indexed documents"):
    for fhash, meta in metadata.items():
        st.write("-", meta.get("filename"))
