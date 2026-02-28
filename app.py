# =========================================================
# Contextual AI Assistant – Streamlit GUI (Fixed Input UI)
# =========================================================

import os
import tempfile
import numpy as np
import torch
import streamlit as st

from pypdf import PdfReader
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSeq2SeqLM,
    pipeline,
)

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.runnables import RunnableLambda


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Contextual AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# GLOBAL STYLING (INPUT FIXED)
# -----------------------------
st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background-color: #ffffff;
    font-family: "Segoe UI", sans-serif;
}

/* HEADINGS */
h1,h2,h3 {
    color: #67e8f9;
}

/* INPUT FIXED HERE */
input, textarea {
    background-color: #0b1320 !important;
    color: #ffffff !important;
    caret-color: #ffffff !important;   /* White Cursor */
    border-radius: 10px;
    border: 2px solid #ffffff !important;  /* White Border */
}

/* Placeholder color */
input::placeholder, textarea::placeholder {
    color: #cbd5e1 !important;
    opacity: 1;
}

/* Focus effect */
input:focus, textarea:focus {
    border: 2px solid #22d3ee !important;
    box-shadow: 0 0 8px rgba(34,211,238,0.6);
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(90deg,#0891b2,#22d3ee);
    color: #022c22;
    font-weight: 700;
    border-radius: 12px;
    padding: 10px 22px;
}

/* GOLD SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#facc15,#d97706,#92400e);
    box-shadow: inset -6px 0 25px rgba(0,0,0,0.35);
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    color: #3b1f00 !important;
    font-weight: 600;
}

/* CHAT BOX */
.chat-box {
    background: #f9fafb;
    padding: 18px;
    border-radius: 14px;
    border-left: 4px solid #0891b2;
    color: #0f172a;
}

footer { visibility: hidden; }

</style>
""", unsafe_allow_html=True)


# -----------------------------
# WELCOME BANNER
# -----------------------------
st.markdown("""
<div style="
    text-align:center;
    font-size:28px;
    font-weight:800;
    margin-bottom:22px;
    padding:14px;
    color:#022c22;
    background: linear-gradient(90deg,#22d3ee,#0891b2);
    border-radius:20px;
">
GenAI-Powered Contextual Assistant
</div>
""", unsafe_allow_html=True)


# -----------------------------
# HEADER
# -----------------------------
st.markdown("<h1>⚡ Contextual AI Assistant</h1>", unsafe_allow_html=True)
st.markdown("📘 Upload PDFs → Ask Questions → Get Context-Aware Answers")


# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("⚙️ Configuration")

top_k = st.sidebar.slider(
    "Number of Retrieved Chunks",
    min_value=2,
    max_value=10,
    value=4
)

st.sidebar.markdown("""
**Features**
- 🔐 Offline & Private
- 📄 Multi-PDF Support
- 🧠 Semantic Search
- 🤖 Open-Source LLM
""")


# -----------------------------
# EMBEDDINGS
# -----------------------------
class TransformerEmbeddings:
    def __init__(self, model_name="distilbert-base-uncased"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            with torch.no_grad():
                output = self.model(**inputs).last_hidden_state.mean(dim=1)
            vectors.append(output.squeeze().cpu().numpy())
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    def __call__(self, text):
        return self.embed_query(text)


# -----------------------------
# FILE UPLOAD
# -----------------------------
uploaded_files = st.file_uploader(
    "📤 Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# -----------------------------
# VECTORSTORE
# -----------------------------
@st.cache_resource(show_spinner=True)
def build_vectorstore(files):
    documents = []

    for uploaded_file in files:
        file_bytes = uploaded_file.getvalue()

        if not file_bytes:
            continue

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            reader = PdfReader(tmp_path)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_num
                            }
                        )
                    )
        finally:
            os.remove(tmp_path)

    if not documents:
        raise ValueError("No valid text found in uploaded PDFs.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    docs = splitter.split_documents(documents)
    embeddings = TransformerEmbeddings()
    return FAISS.from_documents(docs, embeddings)


# -----------------------------
# LOAD LLM
# -----------------------------
@st.cache_resource(show_spinner=True)
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    hf_pipeline = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_length=512,
        temperature=0.2
    )

    def llm_callable(input_data, **kwargs):
        if isinstance(input_data, dict):
            prompt = input_data.get("text", "")
        else:
            prompt = str(input_data)

        return hf_pipeline(prompt)[0]["generated_text"]

    return RunnableLambda(llm_callable)


# -----------------------------
# MAIN APP
# -----------------------------
if uploaded_files:

    with st.spinner("🔮 Building knowledge base..."):
        vectorstore = build_vectorstore(uploaded_files)
        llm = load_llm()

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=vectorstore.as_retriever(search_kwargs={"k": top_k}),
            chain_type="stuff",
            return_source_documents=True
        )

    st.success("✅ Knowledge base ready!")

    query = st.text_input("💬 Ask a question")

    if query:
        with st.spinner("🤖 Thinking..."):
            response = qa_chain(query)

        st.markdown("### 🧠 Answer")
        st.markdown(
            f"<div class='chat-box'>{response['result']}</div>",
            unsafe_allow_html=True
        )

else:
    st.info("⬆️ Upload one or more PDF files to begin")


# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown(
    "<center>⚡ Built with LangChain • FAISS • Transformers • Streamlit</center>",
    unsafe_allow_html=True
)
