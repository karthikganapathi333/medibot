import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# Load environment variables from .env file
load_dotenv()

# Configuration
GROQ_MODEL_ID = os.environ.get("GROQ_MODEL_ID", "qwen/qwen3.8-27b")
FAISS_DB_PATH = "vector_db/faiss_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RETRIEVAL_K = 3
TEMPERATURE = 0.1

@st.cache_resource
def load_vector_db(faiss_db_path):
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(faiss_db_path, embedding_model, allow_dangerous_deserialization=True)

def set_custom_prompt(custom_prompt_template):
    return PromptTemplate(
        input_variables=["context", "question"],
        template=custom_prompt_template
    )

def main():
    st.set_page_config(page_title="MediBot", page_icon="Images/favicon.ico", layout="wide")
    st.title("Ask MediBot!")
    
    # Medical Disclaimer
    st.warning("""
    ⚠️ **Medical Disclaimer**: This chatbot provides information for educational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.
    """)
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Render past chat messages and their source documents from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # If the message contains source documents, render the expander
            if "docs" in message and message["docs"]:
                with st.expander("Show source documents"):
                    for i, doc in enumerate(message["docs"], start=1):
                        source = doc.metadata.get("source", "unknown")
                        page = doc.metadata.get("page", "unknown")
                        st.markdown(f"**Document {i}** — Source: `{source}`, Page: `{page}`\n\n> {doc.page_content[:300]}...")

    prompt = st.chat_input("Enter your question here:")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        custom_prompt_template = """
You are a medical assistant that ONLY answers medical, health, and wellness questions. Follow these strict rules:

1. ONLY answer if the question is about medicine, health, diseases, treatments, anatomy, or wellness
2. Use the provided context if it contains relevant information
3. If the question is NOT medical (history, sports, politics, entertainment, general knowledge, etc.), decline politely saying "I can only answer medical questions."
4. Do NOT use your general knowledge for non-medical topics - refuse immediately
5. Be honest if you don't have medical information - say "I don't have information about this medical topic."
6. Keep answers concise and direct
7. Do NOT include disclaimers in your response - the UI already shows one

Context: {context}
Question: {question}

If the question is medical, answer concisely. If not, decline politely.
"""
        prompt_template = set_custom_prompt(custom_prompt_template)
        
        groq_api_key = os.environ.get("GROQ_API_KEY")
        groq_model_id = GROQ_MODEL_ID

        try:
            # Input validation
            if not prompt or prompt.strip() == "":
                st.warning("Please enter a valid question.")
                return

            # Check API key
            if not groq_api_key:
                error_msg = "⚠️ **API Key Missing**: Please set GROQ_API_KEY in your .env file. Get your free API key from https://console.groq.com/"
                with st.chat_message("assistant"):
                    st.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                return

            vector_store = load_vector_db(FAISS_DB_PATH)
            client = ChatGroq(model=groq_model_id, temperature=TEMPERATURE, api_key=groq_api_key)
            
            retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVAL_K})
            docs = retriever.invoke(prompt)
            context = "\n\n".join(doc.page_content for doc in docs)
            
            formatted_prompt = prompt_template.format(context=context, question=prompt)

            response = client.invoke(formatted_prompt)
            response_content = response.content

            # Display assistant response and current documents
            with st.chat_message("assistant"):
                st.markdown(response_content)
                st.caption("*This information is for educational purposes only. Consult a healthcare professional for medical advice.*")
                with st.expander("Show source documents"):
                    for i, doc in enumerate(docs, start=1):
                        source = doc.metadata.get("source", "unknown")
                        page = doc.metadata.get("page", "unknown")
                        st.markdown(f"**Document {i}** — Source: `{source}`, Page: `{page}`\n\n> {doc.page_content[:300]}...")

            # Save the response content AND the retrieved docs into session state history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": response_content, 
                "docs": docs
            })

        except Exception as e:
            # Handle specific error types
            error_str = str(e)
            
            if "404" in error_str or "model_not_found" in error_str:
                error_msg = f"⚠️ **Model Error**: The model '{groq_model_id}' is not available. Please check your GROQ_MODEL_ID in .env file and update it to a valid model from https://console.groq.com/docs/models"
            elif "400" in error_str or "model_decommissioned" in error_str:
                error_msg = f"⚠️ **Model Decommissioned**: The model '{groq_model_id}' has been decommissioned. Please update GROQ_MODEL_ID in .env file to a current model from https://console.groq.com/docs/models"
            elif "401" in error_str or "403" in error_str or "authentication" in error_str.lower():
                error_msg = "⚠️ **Authentication Error**: Invalid API key. Please check your GROQ_API_KEY in .env file."
            elif "429" in error_str or "rate limit" in error_str.lower():
                error_msg = "⚠️ **Rate Limit Exceeded**: You've exceeded the API rate limit. Please wait a moment and try again."
            elif "context" in error_str.lower() and "exceed" in error_str.lower():
                error_msg = "⚠️ **Context Limit**: Your question is too long. Please try a shorter question."
            elif "no such file" in error_str.lower() or "directory" in error_str.lower():
                error_msg = "⚠️ **Database Missing**: Vector database not found. Please run `python create_memory.py` to build it from your PDF files."
            elif "timeout" in error_str.lower() or "connection" in error_str.lower():
                error_msg = "⚠️ **Connection Error**: Unable to connect to the API. Please check your internet connection and try again."
            else:
                error_msg = f"⚠️ **Error**: {str(e)[:200]}... An unexpected error occurred. Please try again."

            with st.chat_message("assistant"):
                st.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()