"""
AI PDF Chatbot — single-file Streamlit application
Stack: PyMuPDF + FastEmbed + FAISS + Hugging Face Inference Providers

Run:
    pip install -r requirements.txt
    streamlit run ai_pdf_chatbot.py

Create a .env file beside this script:
    HF_TOKEN=hf_your_token
    HF_CHAT_MODEL=Qwen/Qwen2.5-7B-Instruct
"""

import os
import hashlib
from typing import List, Dict, Tuple

import streamlit as st
import fitz  # PyMuPDF
import numpy as np
import faiss
from dotenv import load_dotenv
from fastembed import TextEmbedding
from huggingface_hub import InferenceClient


# -----------------------------
# 1. App configuration
# -----------------------------
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚",
    layout="wide",
)

load_dotenv()

DEFAULT_MODEL = os.getenv("HF_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5


# -----------------------------
# 2. PDF extraction
# -----------------------------
def extract_pdf_pages(pdf_bytes: bytes, filename: str) -> List[Dict]:
    """Extract selectable text from a PDF, preserving 1-based page numbers."""
    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open this PDF: {exc}") from exc

    pages = []
    try:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "filename": filename,
                    "page": page_number,
                    "text": text,
                })
    finally:
        document.close()

    if not pages:
        raise ValueError(
            "No selectable text was found. This may be a scanned PDF; "
            "OCR support is not included in this version."
        )
    return pages


# -----------------------------
# 3. Text chunking
# -----------------------------
def chunk_pages(
    pages: List[Dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    """Chunk each page separately so page citations remain accurate."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "filename": page["filename"],
                    "page": page["page"],
                    "text": piece,
                })
            start += step

    return chunks


# -----------------------------
# 4. Embedding model
# -----------------------------
@st.cache_resource(show_spinner="Loading embedding model (first run may take a little while)...")
def load_embedding_model():
    # FastEmbed downloads a compact embedding model and runs it locally.
    return TextEmbedding(model_name=EMBEDDING_MODEL)


def embed_texts(model, texts: List[str]) -> np.ndarray:
    vectors = np.array(list(model.embed(texts)), dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


# -----------------------------
# 5. Build FAISS index
# -----------------------------
def build_vector_index(chunks: List[Dict], model) -> Tuple[faiss.Index, np.ndarray]:
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(model, texts)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, vectors


# -----------------------------
# 6. Retrieve relevant chunks
# -----------------------------
def retrieve_chunks(
    question: str,
    chunks: List[Dict],
    index: faiss.Index,
    model,
    top_k: int = TOP_K,
) -> List[Dict]:
    query_vector = embed_texts(model, [question])
    k = min(top_k, len(chunks))
    scores, indices = index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        result = dict(chunks[int(idx)])
        result["similarity"] = float(score)
        results.append(result)
    return results


# -----------------------------
# 7. Generate answer with Hugging Face
# -----------------------------
def generate_answer(
    question: str,
    retrieved_chunks: List[Dict],
    token: str,
    model_name: str,
    chat_history: List[Dict],
) -> str:
    client = InferenceClient(token=token)

    context_parts = []
    for item in retrieved_chunks:
        context_parts.append(
            f"[Source: {item['filename']}, page {item['page']}]\n{item['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system_message = (
        "You are a helpful PDF question-answering assistant. "
        "Answer using only the supplied document context. "
        "If the context does not contain the answer, say that you cannot find "
        "the answer in the uploaded PDF. Do not invent facts or page numbers. "
        "Cite supporting sources inline using the format [filename, p. N]. "
        "Explain clearly and use concise language."
    )

    messages = [{"role": "system", "content": system_message}]

    # Keep a short conversational history, excluding any prior system prompts.
    for message in chat_history[-6:]:
        if message.get("role") in ("user", "assistant"):
            messages.append({
                "role": message["role"],
                "content": message["content"],
            })

    messages.append({
        "role": "user",
        "content": (
            f"DOCUMENT CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{question}\n\n"
            "Answer based on the document context and cite the relevant pages."
        ),
    })

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=700,
        temperature=0.2,
    )
    return response.choices[0].message.content or "The model returned an empty response."


# -----------------------------
# 8. Session state
# -----------------------------
for key, default in {
    "chunks": [],
    "faiss_index": None,
    "processed_files": [],
    "chat_history": [],
    "document_signature": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# -----------------------------
# 9. User interface
# -----------------------------
st.title("📚 AI PDF Chatbot")
st.caption(
    "Upload PDF documents and ask questions. Answers are grounded in retrieved "
    "passages and include page references."
)

with st.sidebar:
    st.header("Settings")
    hf_token_input = st.text_input(
        "Hugging Face token",
        value=os.getenv("HF_TOKEN", ""),
        type="password",
        help="Stored only in this running app session. You can also set HF_TOKEN in a .env file.",
    )
    model_name = st.text_input("Chat model", value=DEFAULT_MODEL)
    top_k = st.slider("Retrieved passages", min_value=1, max_value=10, value=TOP_K)
    st.divider()
    st.caption(f"Embedding model: `{EMBEDDING_MODEL}`")
    st.caption("Embeddings run locally; answer generation uses hosted inference.")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    # A stable signature prevents unnecessary reprocessing on Streamlit reruns.
    signature_hash = hashlib.sha256()
    for uploaded in uploaded_files:
        data = uploaded.getvalue()
        signature_hash.update(uploaded.name.encode("utf-8"))
        signature_hash.update(data)
    signature = signature_hash.hexdigest()

    if signature != st.session_state.document_signature:
        with st.spinner("Extracting text and preparing your documents..."):
            try:
                all_pages = []
                file_names = []
                for uploaded in uploaded_files:
                    pdf_bytes = uploaded.getvalue()
                    all_pages.extend(extract_pdf_pages(pdf_bytes, uploaded.name))
                    file_names.append(uploaded.name)

                chunks = chunk_pages(all_pages)
                if not chunks:
                    raise ValueError("No text chunks could be created from these PDFs.")

                embedding_model = load_embedding_model()
                vector_index, _ = build_vector_index(chunks, embedding_model)

                st.session_state.chunks = chunks
                st.session_state.faiss_index = vector_index
                st.session_state.processed_files = file_names
                st.session_state.document_signature = signature
                st.session_state.chat_history = []

                st.success(
                    f"Processed {len(file_names)} PDF(s), "
                    f"{len(all_pages)} text pages and {len(chunks)} chunks."
                )
            except Exception as exc:
                st.error(f"Document processing failed: {exc}")

if st.session_state.chunks:
    st.success(
        "Ready to chat with: " + ", ".join(st.session_state.processed_files)
    )
    left, right = st.columns([3, 1])
    with left:
        st.caption(f"{len(st.session_state.chunks)} text chunks indexed.")
    with right:
        if st.button("Clear documents and chat", use_container_width=True):
            st.session_state.chunks = []
            st.session_state.faiss_index = None
            st.session_state.processed_files = []
            st.session_state.chat_history = []
            st.session_state.document_signature = None
            st.rerun()

    # Render conversation so far.
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved PDF sources"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['filename']} — page {source['page']}** "
                            f"(similarity: {source['similarity']:.3f})"
                        )
                        st.write(source["text"][:1200])

    question = st.chat_input("Ask a question about your PDF...")
    if question:
        if not hf_token_input:
            st.warning("Add your Hugging Face token in the sidebar first.")
        else:
            st.session_state.chat_history.append({
                "role": "user",
                "content": question,
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Searching your PDFs and generating an answer..."):
                        embedding_model = load_embedding_model()
                        retrieved = retrieve_chunks(
                            question,
                            st.session_state.chunks,
                            st.session_state.faiss_index,
                            embedding_model,
                            top_k=top_k,
                        )
                        # Do not include the just-added user question twice in history.
                        history = st.session_state.chat_history[:-1]
                        answer = generate_answer(
                            question,
                            retrieved,
                            hf_token_input,
                            model_name,
                            history,
                        )
                    st.markdown(answer)

                    with st.expander("Retrieved PDF sources"):
                        for source in retrieved:
                            st.markdown(
                                f"**{source['filename']} — page {source['page']}** "
                                f"(similarity: {source['similarity']:.3f})"
                            )
                            st.write(source["text"][:1200])

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved,
                    })
                except Exception as exc:
                    st.error(
                        "I couldn't generate an answer. Check that your token has "
                        "Inference Providers permission, the selected model is "
                        "available through a provider, and your account has quota.\n\n"
                        f"Details: {exc}"
                    )
                    # Keep the user message, but allow another question.
else:
    st.info("Upload PDF files above to begin.")
    st.markdown(
        """
        **How it works**
        1. Extract text from each PDF page.
        2. Split the text into overlapping chunks.
        3. Create local embeddings with FastEmbed.
        4. Store vectors in FAISS for semantic retrieval.
        5. Send the most relevant passages to a Hugging Face chat model.
        """
    )

st.divider()
st.caption(
    "Privacy note: PDF text and embeddings are processed locally in this app. "
    "Retrieved passages and your questions are sent to the selected hosted "
    "Hugging Face inference provider to generate answers."
)
