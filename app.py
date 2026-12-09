import os
import json
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

# Voice Recorder
from audio_recorder_streamlit import audio_recorder
from google.genai import types

from backend.config import (
    BASE_DIR,
    GEMINI_API_KEY,
    GEMINI_MODEL,
)

from backend.langchain_engine import get_resources

from backend.document_processor import (
    extract_text,
    split_document,
)

from backend.rag_pipeline import (
    answer_with_context,
)

from backend.research_engine import (
    search_arxiv,
    search_semantic_scholar,
    research_topic,
)

from backend.knowledge_graph import (
    build_graph,
    graph_summary,
    show_graph,
    graph_statistics,
    get_top_concepts,
    get_top_relationships,
)

from backend.chat_history import (
    save_chat,
    list_chats,
    load_chat,
)


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="AstraMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto", 
)


# =========================================================
# LOAD CUSTOM CSS
# =========================================================

def local_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"CSS file not found: {file_name}")

local_css(str(BASE_DIR / "frontend" / "style.css"))


# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {
    "messages": [],
    "current_chat_name": "AstraMind Chat",
    "pending_prompt": None,
    "indexed_files": [],
    "knowledge_graph": None,
    "selected_history": None,
    "rag_resource": None,
    "chat_model": None,
    "embeddings": None,
    "gemini_client": None,
    "selected_page": "Dashboard", 
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_value(item, key, default=""):
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def extract_ai_text(response):
    if response is None:
        return "No response received."
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        return str(response.get("text", response.get("content", response)))

    text_value = getattr(response, "text", None)
    if text_value:
        return str(text_value)

    content = getattr(response, "content", None)
    if content is not None:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            output = []
            for part in content:
                if isinstance(part, str):
                    output.append(part)
                else:
                    output.append(str(part))
            return "\n".join(output)
        return str(content)
    return str(response)


def initialize_resources():
    if st.session_state.chat_model is not None:
        return True

    if not GEMINI_API_KEY:
        st.error("Gemini API key is missing. Please configure GEMINI_API_KEY.")
        return False

    try:
        with st.spinner("Connecting to AstraMind AI services..."):
            (chat_model, embeddings, gemini_client, rag) = get_resources(GEMINI_API_KEY)
            st.session_state.chat_model = chat_model
            st.session_state.embeddings = embeddings
            st.session_state.gemini_client = gemini_client
            st.session_state.rag_resource = rag
        return True
    except Exception as error:
        st.error(f"Resource initialization failed: {error}")
        return False


def get_rag():
    return st.session_state.rag_resource

def get_chat_model():
    return st.session_state.chat_model

def get_gemini_client():
    return st.session_state.gemini_client


def display_chat_messages():
    for message in st.session_state.messages:
        role = get_value(message, "role", "assistant")
        content = get_value(message, "content", "")
        if role not in ["user", "assistant"]:
            role = "assistant"
        with st.chat_message(role):
            st.markdown(str(content))


def save_current_chat():
    try:
        filename = save_chat(
            st.session_state.messages,
            name=st.session_state.current_chat_name,
        )
        st.success(f"Chat saved successfully: {filename}")
    except Exception as error:
        st.error(f"Unable to save chat: {error}")


def generate_chat_response(question):
    try:
        response = get_chat_model().invoke(question)
        return extract_ai_text(response)
    except Exception as error:
        return f"⚠️ AI Error: {str(error)}"


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("# 🧠 AstraMind AI")
    st.caption("AUTONOMOUS RESEARCH INTELLIGENCE")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Dashboard", "AI Chat", "Documents", "Research Discovery", "Knowledge Graph", "Chat History", "Settings"],
        key="sidebar_nav", 
        index=["Dashboard", "AI Chat", "Documents", "Research Discovery", "Knowledge Graph", "Chat History", "Settings"].index(st.session_state.selected_page)
    )

    if page != st.session_state.selected_page:
        st.session_state.selected_page = page
        st.rerun()

    st.divider()
    if st.session_state.chat_model is not None:
        st.success("AI Engine Connected")
    else:
        st.warning("AI Engine Offline")


# =========================================================
# INITIALIZE AI
# =========================================================
page = st.session_state.selected_page
if page != "Settings":
    initialize_resources()


# =========================================================
# 1. DASHBOARD
# =========================================================

if page == "Dashboard":
    
    # பெரிய தலைப்பு (Title)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="font-family: 'Orbitron'; font-size: 42px; font-weight: 900; color: #ffffff; margin-bottom: 10px;">
            AstraMind <span style="color: #5c3cff;">AI</span>
        </h1>
        <p style="color: #8b92a5; font-size: 16px;">Autonomous Research Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    # System Status (Neon Design)
    if get_chat_model():
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(5, 150, 105, 0.05));
            border: 1px solid #10b981;
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 25px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 0 20px rgba(16, 185, 129, 0.15), inset 0 0 15px rgba(16, 185, 129, 0.1);
            backdrop-filter: blur(10px);
        ">
            <div style="display: flex; align-items: center; gap: 15px;">
                <div style="
                    background: #10b981;
                    height: 15px;
                    width: 15px;
                    border-radius: 50%;
                    box-shadow: 0 0 15px #10b981;
                    animation: pulse 2s infinite;
                "></div>
                <div>
                    <h3 style="margin: 0; color: #10b981; font-family: 'Orbitron'; font-size: 16px; letter-spacing: 1px;">SYSTEM ONLINE</h3>
                    <p style="margin: 0; color: #6ee7b7; font-size: 13px;">AI Engine Connected & Ready</p>
                </div>
            </div>
            <div style="text-align: right;">
                <p style="margin: 0; color: #8b92a5; font-size: 11px; text-transform: uppercase;">Active Model</p>
                <p style="margin: 0; color: #fff; font-size: 14px; font-weight: 600;">Gemini 1.5 Flash</p>
            </div>
        </div>
        <style>
        @keyframes pulse {
            0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
            70% { transform: scale(1); box-shadow: 0 0 0 10px rgba(16, 185, 129, 0); }
            100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
        }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.1), rgba(185, 28, 28, 0.05));
            border: 1px solid #ef4444;
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 25px;
            box-shadow: 0 0 20px rgba(239, 68, 68, 0.15);
        ">
            <h3 style="margin: 0; color: #ef4444; font-family: 'Orbitron'; font-size: 16px;">⚠️ SYSTEM OFFLINE</h3>
            <p style="margin: 5px 0 0 0; color: #fca5a5; font-size: 13px;">AI Engine is not initialized. Check settings.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Quick Navigation
    st.markdown("<h3 style='font-family: Orbitron; font-size: 20px; color: #60a5fa; margin-bottom: 20px;'>🧭 Quick Navigation</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💬 AI Chat", use_container_width=True):
            st.session_state.selected_page = "AI Chat"
            st.rerun()
        if st.button("📄 Documents", use_container_width=True):
            st.session_state.selected_page = "Documents"
            st.rerun()
        if st.button("🕸️ Knowledge Graph", use_container_width=True):
            st.session_state.selected_page = "Knowledge Graph"
            st.rerun()
            
    with col2:
        if st.button("🔍 Research Discovery", use_container_width=True):
            st.session_state.selected_page = "Research Discovery"
            st.rerun()
        if st.button("🕒 Chat History", use_container_width=True):
            st.session_state.selected_page = "Chat History"
            st.rerun()
        if st.button("⚙️ Settings", use_container_width=True):
            st.session_state.selected_page = "Settings"
            st.rerun()


# =========================================================
# 2. AI CHAT
# =========================================================

elif page == "AI Chat":
    
    # 1. ஹெடர் பகுதி
    st.markdown("""
    <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px;">
        <div style="display: flex; align-items: center; gap: 12px;">
            <div style="font-size: 32px; filter: drop-shadow(0 0 10px #8b5cf6);">🧠</div>
            <div>
                <h1 style="margin: 0; font-family: 'Inter'; color: #fff; font-size: 24px; font-weight: 700;">AstraMind <span style="color: #5c3cff;">AI</span></h1>
                <p style="margin: 0; color: #8b92a5; font-size: 12px;">Autonomous Research Intelligence</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if get_chat_model() is None:
        st.warning("AI service is not available. Check your API configuration.")
        st.stop()

    # 2. வெல்கம் கார்டு (Welcome Card)
    if len(st.session_state.messages) == 0:
        st.markdown("""
        <div class="welcome-card">
            <div style="font-size: 22px; font-weight: 600; color: #fff; margin-bottom: 5px;">Hello, Saravanan 👋</div>
            <div style="color: #8b92a5; font-size: 14px; margin-bottom: 20px;">How can I help you with your research today?</div>
            
            <div class="option-grid">
                <div class="option-item">
                    <div class="option-title">📄 Explain a research paper</div>
                    <div class="option-desc">Get a simple explanation of any research paper.</div>
                </div>
                <div class="option-item">
                    <div class="option-title">🔍 Search latest papers</div>
                    <div class="option-desc">Find recent papers from arXiv & Semantic Scholar.</div>
                </div>
                <div class="option-item">
                    <div class="option-title">🕸️ Build Knowledge Graph</div>
                    <div class="option-desc">Visualize connections between concepts & papers.</div>
                </div>
                <div class="option-item">
                    <div class="option-title">✨ Summarize a document</div>
                    <div class="option-desc">Get a concise summary of your documents.</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 3. சாட் வரலாறு
    display_chat_messages()

    st.markdown("<br>", unsafe_allow_html=True)
    
    # 4. வாய்ஸ் இன்புட்
    col1, col2 = st.columns([1, 8])
    with col1:
        audio_bytes = audio_recorder(text="🎤", icon_size="1x", key="recorder")
    
    if audio_bytes:
        try:
            response = get_gemini_client().models.generate_content(
                model="gemini-1.5-flash",
                contents=[
                    "Transcribe this audio to text accurately. Only return the transcription.",
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
                ]
            )
            voice_prompt = response.text.strip()
            if voice_prompt:
                st.session_state.pending_prompt = voice_prompt
                st.rerun()
        except Exception as e:
            st.error(f"Voice error: {e}")

    # 5. சாட் இன்புட்
    prompt = st.chat_input("Type your question here...")

    if st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("AstraMind AI is thinking..."):
                answer = generate_chat_response(prompt)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

    # 6. கீழ் பகுதி (AI Ready Badge)
    st.markdown("""
    <div style="text-align: center; margin-top: 20px;">
        <div style="display: inline-flex; align-items: center; gap: 8px; background: rgba(16, 185, 129, 0.1); border: 1px solid #10b981; padding: 6px 16px; border-radius: 30px; margin-bottom: 15px;">
            <span style="height: 8px; width: 8px; background-color: #10b981; border-radius: 50%; display: inline-block; box-shadow: 0 0 10px #10b981;"></span>
            <span style="color: #10b981; font-size: 12px; font-weight: 600;">AI Ready</span>
        </div>
        <p style="color: #475569; font-size: 11px; margin-top: 5px;">
            AstraMind AI can make mistakes. Verify important information.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 3. DOCUMENTS
# =========================================================

elif page == "Documents":
    st.markdown("## 📄 Document Intelligence")
    if get_rag() is None: st.stop()

    uploaded_files = st.file_uploader("Upload Documents", type=["pdf", "docx", "txt", "csv"], accept_multiple_files=True)
    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.indexed_files:
                if st.button(f"Index {file.name}", use_container_width=True):
                    try:
                        text = extract_text(file.name, file.getvalue())
                        chunks = split_document(text)
                        get_rag().add_chunks(file.name, chunks)
                        st.session_state.indexed_files.append(file.name)
                        st.success("Indexed!")
                    except Exception as e: st.error(f"Error: {e}")

    st.divider()
    question = st.text_input("Ask a question about your documents")
    if st.button("🔍 Search", use_container_width=True):
        if question:
            results = get_rag().search(question, top_k=5)
            if results:
                ans = answer_with_context(get_chat_model(), question, results)
                st.info(extract_ai_text(ans))
            else: st.warning("No results.")


# =========================================================
# 4. RESEARCH DISCOVERY
# =========================================================

elif page == "Research Discovery":
    st.markdown("## 🔬 Research Discovery")
    report_topic = st.text_input("Enter research topic")
    if st.button("🚀 Generate Report", use_container_width=True):
        if report_topic:
            with st.spinner("Generating..."):
                result = research_topic(get_gemini_client(), report_topic)
                st.markdown(extract_ai_text(result))


# =========================================================
# 5. KNOWLEDGE GRAPH
# =========================================================

elif page == "Knowledge Graph":
    st.markdown("## 🕸️ Knowledge Graph")
    rag = get_rag()
    if rag and hasattr(rag, "documents") and rag.documents:
        graph = build_graph(rag.documents)
        st.info(graph_summary(graph))
        show_graph(graph)
    else:
        st.warning("No documents indexed.")


# =========================================================
# 6. CHAT HISTORY
# =========================================================

elif page == "Chat History":
    st.markdown("## 🗂️ Chat History")
    files = list_chats()
    if not files: st.info("No history.")
    else:
        sel = st.selectbox("Select conversation", files)
        if st.button("📂 Load Conversation", use_container_width=True):
            msgs = load_chat(sel)
            st.session_state.messages = msgs
            st.session_state.selected_page = "AI Chat"
            st.rerun()


# =========================================================
# 7. SETTINGS
# =========================================================

elif page == "Settings":
    st.markdown("## ⚙️ Settings")
    st.write("**Model:**", GEMINI_MODEL)
    st.write("**API Status:**", "✅ Connected" if GEMINI_API_KEY else "❌ Missing")
