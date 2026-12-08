import os
from google import genai

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from backend.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_EMBEDDING_MODEL,
)

# உங்கள் RAG பைப்லைன் இங்கே இருக்க வேண்டும்
from backend.rag_pipeline import LocalRAG


# =====================================
# 1. Configure Gemini API Key
# =====================================

def configure_api_key(api_key=None):
    """
    API Key-ஐ செட் செய்யும் பங்க்ஷன். 
    இது .env அல்லது Streamlit Secrets-ல் இருந்து எடுக்கும்.
    """
    key = api_key or GEMINI_API_KEY

    if not key:
        raise ValueError(
            "Gemini API key is missing. Check your .env or Streamlit Secrets."
        )

    # LangChain மற்றும் Google SDK இரண்டும் இதைப் பயன்படுத்தும்
    os.environ["GOOGLE_API_KEY"] = key

    return key


# =====================================
# 2. Chat Model
# =====================================

def get_chat_model(api_key=None):
    """உரையாடலுக்கான Gemini மாடலை உருவாக்கும்."""
    key = configure_api_key(api_key)

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=key,
        temperature=0.3,
        max_output_tokens=4096,
        convert_system_message_to_human=True
    )


# =====================================
# 3. Embedding Model
# =====================================

def get_embeddings(api_key=None):
    """ஆவணங்களைத் தேடுவதற்கான Embeddings மாடலை உருவாக்கும்."""
    key = configure_api_key(api_key)

    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=key,
    )


# =====================================
# 4. Gemini Client (Direct API)
# =====================================

def get_gemini_client(api_key=None):
    """Research Discovery போன்ற நேரடி அழைப்புகளுக்கான Client."""
    key = configure_api_key(api_key)

    # google-genai SDK புதிய முறை
    return genai.Client(api_key=key)


# =====================================
# 5. Initialize All Resources
# =====================================

def get_resources(api_key=None):
    """
    அனைத்து AI வளங்களையும் (Chat, Embeddings, Client, RAG) ஒன்றாக 
    Initialization செய்து திருப்பித் தரும்.
    """
    key = configure_api_key(api_key)

    chat_model = get_chat_model(key)
    embeddings = get_embeddings(key)
    gemini_client = get_gemini_client(key)

    # RAG-ஐ உருவாக்குதல்
    rag = LocalRAG(
        embeddings=embeddings
    )

    return (
        chat_model,
        embeddings,
        gemini_client,
        rag,
    )
