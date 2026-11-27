# ==========================================
# AI RESUME AND JOB MATCHING ASSISTANT
# File: app.py
# ==========================================

import streamlit as st

from rag import answer_question


# Page Configuration
st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide"
)


# Custom Title
st.title("📄 AI Resume & Job Matching Assistant")

st.markdown("""
### 🤖 Welcome to Your AI Resume Assistant!

Ask questions about your resume, technical skills,
education, internship and job matching.
""")

st.divider()


# Sidebar
with st.sidebar:

    st.title("⚙️ Project Information")

    st.success("RAG Pipeline Connected")

    st.markdown("""
    **Features:**

    - 📄 Resume Analysis
    - 💬 AI Question Answering
    - 🧠 Skills Identification
    - 💼 Job Description Matching
    - 🚀 Career Suggestions
    """)

    st.divider()

    st.info("Powered by Groq LLM + FAISS + LangChain")


# Initialize Chat History
if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 Ask me anything about your resume."
        }
    ]


# Display Chat History
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# User Input
user_question = st.chat_input(
    "Ask something about your resume..."
)


# Generate Answer
if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("🤖 Analyzing your resume..."):

            try:

                answer = answer_question(user_question)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Error: {e}")


# Footer
st.divider()

st.caption(
    "AI Resume & Job Matching Assistant | Built using Python, "
    "LangChain, FAISS, Groq and Streamlit"
)