import streamlit as st                                          #user interface
from langchain_community.document_loaders import PyPDFLoader    #RAG pipeline orchestration
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS              #vector similarity search
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline        #embeddings and language model

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ---------------- CONFIG ----------------
PDF_PATH = "medical.pdf"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"   # small, free, CPU-friendly

# ---------------- UI ----------------
st.set_page_config(page_title="Clinical Decision Support System")
st.title("🩺 Clinical Decision Support System")
st.write("Using Retrieval-Augmented Generation (RAG)")

# ---------------- LOAD PDF ----------------
@st.cache_resource
def load_pdf():
    loader = PyPDFLoader(PDF_PATH)
    return loader.load()

documents = load_pdf()

# ---------------- SPLIT TEXT ----------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)

# ---------------- EMBEDDINGS (Hugging Face) ----------------
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

# ---------------- VECTOR STORE ----------------
vectorstore = FAISS.from_documents(chunks, embeddings)

# ---------------- LLM (Hugging Face, local inference) ----------------
@st.cache_resource
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256
    )
    return HuggingFacePipeline(pipeline=pipe)

llm = load_llm()

# ---------------- RAG CHAIN ----------------
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type="stuff"
)

# ---------------- USER INPUT ----------------
query = st.text_area(
    "Enter patient symptoms or medical query:",
    placeholder="Example: What are the symptoms of diabetes?"
)

if st.button("Get Clinical Recommendation"):
    if query.strip():
        answer = qa.run(query)
        st.subheader("Clinical Recommendation")
        st.write(answer)
        st.info("For educational purposes only. Not a medical replacement.")
    else:
        st.warning("Please enter a query")
