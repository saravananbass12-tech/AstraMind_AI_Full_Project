import os
import json
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from audio_recorder_streamlit import audio_recorder
from google.genai import types

from backend.config import BASE_DIR, GEMINI_API_KEY, GEMINI_MODEL
from backend.langchain_engine import get_resources
from backend.document_processor import extract_text, split_document
from backend.rag_pipeline import answer_with_context
from backend.research_engine import search_arxiv, search_semantic_scholar, research_topic
from backend.knowledge_graph import build_graph, graph_summary, show_graph, graph_statistics, get_top_concepts, get_top_relationships
from backend.chat_history import save_chat, list_chats, load_chat

# =========================================================
# CONFIGURATION
# =========================================================
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="AstraMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto", # மெனு ஐகான் தெரிய இது அவசியம்
)

# CSS லோட் செய்தல்
def local_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except Exception:
        pass
local_css(str(BASE_DIR / "frontend" / "style.css"))


# =========================================================
# SESSION STATE
# =========================================================
if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Dashboard"

if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_chat_name" not in st.session_state:
    st.session_state.current_chat_name = "AstraMind Chat"
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "chat_model" not in st.session_state:
    st.session_state.chat_model = None
if "rag_resource" not in st.session_state:
    st.session_state.rag_resource = None
if "gemini_client" not in st.session_state:
    st.session_state.gemini_client = None
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# =========================================================
# HELPER FUNCTIONS
# =========================================================
def change_page(page_name):
    st.session_state.selected_page = page_name
    st.rerun()

def get_value(item, key, default=""):
    if isinstance(item, dict): return item.get(key, default)
    return getattr(item, key, default)

def extract_ai_text(response):
    if response is None: return "No response."
    if isinstance(response, str): return response
    if isinstance(response, dict): return str(response.get("text", response.get("content", response)))
    text_value = getattr(response, "text", None)
    if text_value: return str(text_value)
    content = getattr(response, "content", None)
    if content:
        if isinstance(content, str): return content
        if isinstance(content, list): return "\n".join([str(p) for p in content])
    return str(response)

def initialize_resources():
    if st.session_state.chat_model is not None: return True
    if not GEMINI_API_KEY: return False
    try:
        with st.spinner("Connecting..."):
            (chat_model, embeddings, gemini_client, rag) = get_resources(GEMINI_API_KEY)
            st.session_state.chat_model = chat_model
            st.session_state.gemini_client = gemini_client
            st.session_state.rag_resource = rag
        return True
    except Exception as e:
        st.error(f"Error: {e}")
        return False

def get_rag(): return st.session_state.rag_resource
def get_chat_model(): return st.session_state.chat_model
def get_gemini_client(): return st.session_state.gemini_client

def generate_chat_response(question):
    try:
        response = get_chat_model().invoke(question)
        return extract_ai_text(response)
    except Exception as error:
        return f"⚠️ Error: {str(error)}"


# =========================================================
# SIDEBAR NAVIGATION (Native Streamlit Sidebar)
# =========================================================
with st.sidebar:
    st.markdown("# 🧠 AstraMind AI")
    st.caption("AUTONOMOUS RESEARCH INTELLIGENCE")
    st.divider()

    # sidebar radio மூலம் பக்கங்களை மாற்றுதல்
    page = st.radio(
        "Navigation",
        ["Dashboard", "AI Chat", "Documents", "Research Discovery", "Knowledge Graph", "Chat History", "Settings"],
        key="sidebar_nav", 
        index=["Dashboard", "AI Chat", "Documents", "Research Discovery", "Knowledge Graph", "Chat History", "Settings"].index(st.session_state.selected_page)
    )

    # Radio மாறினால் session_state-ஐ அப்டேட் செய்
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
    st.markdown("## 🧠 AstraMind AI")
    st.markdown("### Welcome to your research assistant")
    
    # System Status
    if get_chat_model():
        st.success("✅ System Online")
    else:
        st.error("❌ System Offline")

    st.divider()

    # Navigation Buttons (Dashboard-ல் மட்டும்)
    st.markdown("### 🚀 Quick Navigation")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("💬 AI Chat", use_container_width=True):
            change_page("AI Chat")
        if st.button("📄 Documents", use_container_width=True):
            change_page("Documents")
        if st.button("🕸️ Knowledge Graph", use_container_width=True):
            change_page("Knowledge Graph")
            
    with col2:
        if st.button("🔍 Research Discovery", use_container_width=True):
            change_page("Research Discovery")
        if st.button("🕒 Chat History", use_container_width=True):
            change_page("Chat History")
        if st.button("⚙️ Settings", use_container_width=True):
            change_page("Settings")


# =========================================================
# 2. AI CHAT
# =========================================================
elif page == "AI Chat":
    st.markdown("## 💬 AI Chat")

    # Welcome Card
    st.markdown("""
    <div style="background: #111424; padding: 20px; border-radius: 15px; margin-bottom: 20px;">
        <h3 style="margin:0; color: #fff;">Hello, Saravanan 👋</h3>
        <p style="color: #8b92a5; margin-top: 5px;">How can I help you today?</p>
    </div>
    """, unsafe_allow_html=True)

    # Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Voice Input
    audio_bytes = audio_recorder(text="Voice Input", icon_size="1.5x", key="recorder")
    if audio_bytes:
        try:
            response = get_gemini_client().models.generate_content(
                model="gemini-1.5-flash",
                contents=["Transcribe accurately.", types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")]
            )
            st.session_state.pending_prompt = response.text.strip()
            st.rerun()
        except Exception: pass

    # Chat Input
    prompt = st.chat_input("Type your question here...")
    if st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = generate_chat_response(prompt)
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Save Chat", use_container_width=True):
            if st.session_state.messages:
                st.session_state.current_chat_name = f"Chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                save_chat(st.session_state.messages, name=st.session_state.current_chat_name)
                st.success("Saved!")
    with col2:
        if st.button("🧹 Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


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
            change_page("AI Chat")


# =========================================================
# 7. SETTINGS
# =========================================================
elif page == "Settings":
    st.markdown("## ⚙️ Settings")
    st.write("**Model:**", GEMINI_MODEL)
    st.write("**API Status:**", "✅ Connected" if GEMINI_API_KEY else "❌ Missing")
