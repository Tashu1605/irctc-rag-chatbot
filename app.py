import streamlit as st
import os

from openai import OpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------- PAGE ----------------
st.set_page_config(page_title="IRCTC RAG Chatbot", page_icon="🚆")

st.title("🚆 IRCTC RAG Chatbot")

# ---------------- GROQ CLIENT ----------------
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# ---------------- EMBEDDINGS ----------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------- LOAD DATA ----------------
loader = TextLoader("data.txt")
documents = loader.load()

# ---------------- SPLIT TEXT ----------------
text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = text_splitter.split_documents(documents)

# ---------------- CREATE VECTOR DB ----------------
db = FAISS.from_documents(docs, embeddings)

# ---------------- USER INPUT ----------------
query = st.text_input("Ask anything about IRCTC:")

if query:

    # Retrieve relevant chunks
    results = db.similarity_search(query, k=3)

    context = "\n".join(
        [doc.page_content for doc in results]
    )

    # Prompt
    prompt = f"""
You are an IRCTC assistant.

Answer the user question using the provided context.

Context:
{context}

Question:
{query}
"""

    # LLM Response
    with st.spinner("Thinking..."):

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answer = response.choices[0].message.content

    # Show answer
    st.subheader("✅ Answer:")
    st.write(answer)

    # Show retrieved chunks
    with st.expander("📚 Retrieved Chunks"):
        for doc in results:
            st.write(doc.page_content)
            st.write("-----")