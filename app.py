import streamlit as st
import os
from openai import OpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------
# UI
# -----------------------
st.set_page_config(page_title="IRCTC Chatbot", page_icon="🤖")
st.title("🚆 IRCTC Chatbot (FREE API)")

# -----------------------
# Groq API
# -----------------------
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# -----------------------
# Load FAISS
# -----------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# -----------------------
# Input
# -----------------------
query = st.text_input("Ask anything about IRCTC:")

# -----------------------
# Logic
# -----------------------
if query:

    docs = db.similarity_search(query, k=3)

    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
You are an expert IRCTC assistant.

Give a COMPLETE and STEP-BY-STEP answer.

Use the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    answer = response.choices[0].message.content.strip()

    st.markdown("### ✅ Answer:")
    st.write(answer)

    # Debug
    with st.expander("📚 Retrieved Chunks"):
        for doc in docs:
            st.write(doc.page_content)