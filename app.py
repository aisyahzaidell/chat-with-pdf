import streamlit as st
import PyPDF2
from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline

# Load models once
embedder = SentenceTransformer("all-MiniLM-L6-v2")
qa_model = pipeline("text2text-generation", model="google/flan-t5-base")

st.title("📄 Chat with your PDF")
st.write("Upload a PDF and ask questions!")

# Upload PDF
pdf_file = st.file_uploader("Upload PDF", type=["pdf"])

if pdf_file:
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()

    # Split into chunks
    chunk_size = 500
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

    # Build vector index
    embeddings = embedder.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # Ask questions
    question = st.text_input("Ask a question about the PDF:")
    if question:
        q_emb = embedder.encode([question])
        D, I = index.search(q_emb, 3)
        context = " ".join([chunks[i] for i in I[0]])

        prompt = f"Answer based only on this context:\n{context}\n\nQuestion: {question}"
        result = qa_model(prompt, max_length=512, truncation=True)

        st.write("**Answer:**", result[0]["generated_text"])
