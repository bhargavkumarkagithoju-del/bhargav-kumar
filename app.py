import streamlit as st
import fitz  # PyMuPDF
import os
import tempfile
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import List, Tuple

# -------------------------
# Load models globally
# -------------------------
EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")  # Fast & effective for semantic search
QA_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.1"  # Swap with IBM Granite if available
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_qa_pipeline():
    tokenizer = AutoTokenizer.from_pretrained(QA_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(QA_MODEL_NAME, torch_dtype=torch.float16 if DEVICE=="cuda" else torch.float32)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if DEVICE=="cuda" else -1)
    return pipe

qa_pipeline = load_qa_pipeline()

# -------------------------
# PDF Processing
# -------------------------
def extract_text_from_pdf(pdf_file) -> str:
    text = ""
    doc = fitz.open(pdf_file)
    for page in doc:
        text += page.get_text()
    return text

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
    return chunks

# -------------------------
# Vector Store with FAISS
# -------------------------
class SemanticSearch:
    def __init__(self):
        self.index = None
        self.text_chunks = []
        self.embeddings = []

    def build_index(self, chunks: List[str]):
        self.text_chunks = chunks
        self.embeddings = EMBEDDING_MODEL.encode(chunks, convert_to_tensor=True, show_progress_bar=True)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings.cpu().numpy())

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        query_embedding = EMBEDDING_MODEL.encode([query], convert_to_tensor=True)
        D, I = self.index.search(query_embedding.cpu().numpy(), top_k)
        results = [(self.text_chunks[i], float(D[0][idx])) for idx, i in enumerate(I[0])]
        return results

semantic_search = SemanticSearch()

# -------------------------
# Answer Generation
# -------------------------
def generate_answer(query: str, retrieved_chunks: List[str]) -> str:
    context = "\n\n".join(retrieved_chunks)
    prompt = f"""You are StudyMate, an academic assistant. Use the context below to answer the question.
    
Context:
{context}

Question:
{query}

Answer:"""
    outputs = qa_pipeline(prompt, max_new_tokens=300, do_sample=True, temperature=0.7)
    return outputs[0]["generated_text"].split("Answer:")[-1].strip()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📘 StudyMate – AI Academic Assistant")

with st.sidebar:
    st.header("📄 Upload PDFs")
    uploaded_files = st.file_uploader("Upload one or more academic PDFs", type=["pdf"], accept_multiple_files=True)

    if st.button("🔍 Process Documents"):
        all_text = ""
        with st.spinner("Extracting and indexing text..."):
            for pdf in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                    tmp_file.write(pdf.read())
                    tmp_path = tmp_file.name
                text = extract_text_from_pdf(tmp_path)
                all_text += text + "\n"
                os.unlink(tmp_path)
            chunks = chunk_text(all_text)
            semantic_search.build_index(chunks)
        st.success("Documents processed and indexed successfully!")

# Main question-answer interface
if semantic_search.index is not None:
    st.subheader("💬 Ask a Question")
    user_question = st.text_input("Type your academic question based on the uploaded materials:")

    if st.button("🎯 Get Answer") and user_question:
        with st.spinner("Searching and generating answer..."):
            top_chunks = [chunk for chunk, _ in semantic_search.search(user_question)]
            answer = generate_answer(user_question, top_chunks)
        st.markdown("### ✅ Answer")
        st.write(answer)

        with st.expander("📚 Source Context"):
            for idx, chunk in enumerate(top_chunks):
                st.markdown(f"**Chunk {idx+1}:**")
                st.write(chunk)
else:
    st.info("Please upload and process at least one PDF to begin.")


