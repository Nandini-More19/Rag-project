# ==========================================
# AI RESUME ASSISTANT - RAG PIPELINE
# File: rag.py
# ==========================================

import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# Load Environment Variables
BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("Groq API Key Not Found! Check your .env file.")


# Load Embedding Model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Load FAISS Vector Database
DB_PATH = BASE_DIR / "faiss_resume_db"

if not DB_PATH.exists():
    raise FileNotFoundError(
        "FAISS database not found! Run Notebook Step 6 first."
    )

vector_store = FAISS.load_local(
    str(DB_PATH),
    embedding_model,
    allow_dangerous_deserialization=True
)


# Create Retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)


# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=groq_api_key
)


# Create RAG Prompt
prompt = ChatPromptTemplate.from_template("""
You are an intelligent AI Resume Assistant.

Answer the user's question based only on the
provided resume context.

If information is not available, clearly say:
"This information is not available in the resume."

Resume Context:
{context}

User Question:
{question}

Provide a clear and helpful answer.
""")


# RAG Question Answering Function
def answer_question(question):

    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    formatted_prompt = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(formatted_prompt)

    return response.content


print("RAG Pipeline Created Successfully!")