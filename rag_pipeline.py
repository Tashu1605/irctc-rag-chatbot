from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Load data
with open("data/irctc_data.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# Split Q&A pairs
qa_pairs = raw_text.split("\n\n")

documents = []

for pair in qa_pairs:
    if "Q:" in pair and "A:" in pair:
        q = pair.split("A:")[0].replace("Q:", "").strip()
        a = pair.split("A:")[1].strip()

        documents.append(
            Document(
                page_content=a,
                metadata={"question": q}
            )
        )

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS index
db = FAISS.from_documents(documents, embeddings)

db.save_local("faiss_index")

print("✅ FAISS index created successfully!")