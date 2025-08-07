import streamlit as st
import os
import shutil
from rag_engine import create_rag_chain, load_vectorstore
from utils import load_pdfs_from_folder, chunk_and_embed

st.set_page_config(page_title="📚 Local Policy RAG Chatbot")

UPLOAD_FOLDER = "uploaded_pdfs"
VECTORSTORE_PATH = "vectorstore"

st.title("📄 Ask Your Policies & Procedures (Offline RAG Bot)")

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

uploaded_files = st.file_uploader("Upload PDF documents", type="pdf", accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        with open(os.path.join(UPLOAD_FOLDER, uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getbuffer())
    st.success("PDFs uploaded!")

    if st.button("📚 Embed PDFs"):
        with st.spinner("Embedding and indexing..."):
            docs = load_pdfs_from_folder(UPLOAD_FOLDER)
            chunk_and_embed(docs, VECTORSTORE_PATH)
            st.success("Vector store created!")

st.divider()
st.subheader("💬 Ask a question:")

query = st.text_input("Your question:")

if query:
    vectorstore = load_vectorstore(VECTORSTORE_PATH)
    rag_chain = create_rag_chain(vectorstore)
    result = rag_chain({"query": query})

    st.markdown("### ✅ Answer:")
    st.write(result['result'])

    with st.expander("🔍 Source context"):
        for doc in result['source_documents']:
            st.markdown(doc.page_content[:400] + "...")

if st.button("♻️ Reset All"):
    shutil.rmtree(UPLOAD_FOLDER, ignore_errors=True)
    shutil.rmtree(VECTORSTORE_PATH, ignore_errors=True)
    st.rerun()
