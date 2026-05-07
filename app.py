import streamlit as st
import os

from openai import OpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------- UI ----------------
st.set_page_config(page_title="IRCTC RAG Chatbot", page_icon="🚆")
st.title("🚆 IRCTC RAG Chatbot")

# ---------------- API ----------------
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# ---------------- Embeddings ----------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------- LOAD + SPLIT DATA ----------------
loader = TextLoader("data.txt")
documents = loader.load()

text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = text_splitter.split_documents(documents)

# ---------------- CREATE FAISS ----------------
db = FAISS.from_documents(docs, embeddings)

# ---------------- USER INPUT ----------------
query = st.text_input("Ask anything about IRCTC:")

if query:
    # Retrieve relevant docs
    results = db.similarity_search(query, k=3)
    context = "\n".join([doc.page_content for doc in results])

    # Prompt
    prompt = f"""
    You are an IRCTC assistant.

    Use the below context to answer the question clearly.

    Context:
    {context}

    Question:
    {query}
    """

    with st.spinner("Thinking..."):
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "user", "content": prompt}
=            ]
        )

        answer = response.choices[0].message.content

    st.markdown("### ✅ Answer:")
    st.write(answer)