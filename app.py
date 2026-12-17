import os
import json
from datetime import datetime
import io

import streamlit as st
from dotenv import load_dotenv
from gtts import gTTS

from google.genai import types

from backend.config import (
    BASE_DIR,
    GEMINI_API_KEY,
    GEMINI_MODEL,
)

from backend.langchain_engine import get_resources
from backend.document_processor import extract_text, split_document
from backend.rag_pipeline import answer_with_context
from backend.research_engine import search_arxiv, search_semantic_scholar, research_topic
from backend.knowledge_graph import (
    build_graph, 
    graph_summary, 
    show_graph, 
    graph_statistics, 
    get_top_concepts, 
    get_top_relationships,
    show_chart
)
from backend.chat_history import save_chat, list_chats, load_chat

# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="AstraMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# LOAD CUSTOM CSS
# =========================================================

def local_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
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
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "chat_model" not in st.session_state:
    st.session_state.chat_model = None
if "rag_resource" not in st.session_state:
    st.session_state.rag_resource = None
if "gemini_client" not in st.session_state:
    st.session_state.gemini_client = None
if "last_audio" not in st.session_state:
    st.session_state.last_audio = None
if "saved_chats" not in st.session_state:
    st.session_state.saved_chats = {}

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_value(item, key, default=""):
    if isinstance(item, dict):
        return item.get(key, default)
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

def play_text_to_speech(text):
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        st.audio(audio_fp, format="audio/mp3")
    except Exception as e:
        pass 

# =========================================================
# 🎤 VOICE TO TEXT (English - Gemini 3.5 Flash Lite)
# =========================================================

def transcribe_audio(audio_bytes):
    try:
        if not audio_bytes or len(audio_bytes) < 100:
            return None

        client = get_gemini_client()
        if not client:
            st.error("AI Service is not connected.")
            return None

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                "Transcribe this audio to English text accurately. Only return the transcription, no extra words.",
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
            ]
        )
        
        transcription = response.text.strip()
        if not transcription:
            return None
        return transcription
        
    except Exception as e:
        st.error(f"Voice transcription error: {e}")
        return None

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("# 🧠 AstraMind AI")
    st.caption("AUTONOMOUS RESEARCH INTELLIGENCE")
    st.divider()

    if st.button("🏠 Dashboard", use_container_width=True):
        st.session_state.selected_page = "Dashboard"
        st.rerun()
    if st.button("💬 AI Chat", use_container_width=True):
        st.session_state.selected_page = "AI Chat"
        st.rerun()
    if st.button("📄 Documents", use_container_width=True):
        st.session_state.selected_page = "Documents"
        st.rerun()
    if st.button("🔍 Research Discovery", use_container_width=True):
        st.session_state.selected_page = "Research Discovery"
        st.rerun()
    if st.button("🕸️ Knowledge Graph", use_container_width=True):
        st.session_state.selected_page = "Knowledge Graph"
        st.rerun()
    if st.button("🕒 Chat History", use_container_width=True):
        st.session_state.selected_page = "Chat History"
        st.rerun()
    if st.button("⚙️ Settings", use_container_width=True):
        st.session_state.selected_page = "Settings"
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
    st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="font-family: 'Orbitron'; font-size: 42px; font-weight: 900; color: #ffffff; margin-bottom: 10px;">
            AstraMind <span style="color: #5c3cff;">AI</span>
        </h1>
        <p style="color: #8b92a5; font-size: 16px;">Autonomous Research Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    if get_chat_model():
        st.markdown("""
        <div class="status-card">
            <div class="status-left">
                <div class="status-dot"></div>
                <div class="status-text">
                    <h3 class="status-title">SYSTEM ONLINE</h3>
                    <p class="status-subtitle">AI Engine Connected</p>
                </div>
            </div>
            <div class="status-right">
                <p class="status-label">MODEL</p>
                <p class="status-model">Gemini 1.5 Flash</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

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
# 2. AI CHAT (English Voice Input + Save Chat)
# =========================================================

elif page == "AI Chat":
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
        st.warning("AI service is not available.")
        st.stop()

    if len(st.session_state.messages) == 0:
        st.markdown("""
        <div class="welcome-card">
            <div style="font-size: 22px; font-weight: 600; color: #fff; margin-bottom: 5px;">Hello, Saravanan 👋</div>
            <div style="color: #8b92a5; font-size: 14px; margin-bottom: 20px;">How can I help you with your research today?</div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📄 Explain a research paper", use_container_width=True):
                st.session_state.pending_prompt = "Explain a research paper."
                st.rerun()
            if st.button("🕸️ Build Knowledge Graph", use_container_width=True):
                st.session_state.selected_page = "Knowledge Graph"
                st.rerun()
        with col2:
            if st.button("🔍 Search latest papers", use_container_width=True):
                st.session_state.pending_prompt = "Find recent papers from arXiv."
                st.rerun()
            if st.button("✨ Summarize a document", use_container_width=True):
                st.session_state.pending_prompt = "Summarize the uploaded document."
                st.rerun()

    # Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                play_text_to_speech(message["content"])

    # Save Chat Button
    if len(st.session_state.messages) > 0:
        if st.button("💾 Save Current Chat", use_container_width=True):
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            chat_name = f"Chat - {timestamp}"
            st.session_state.saved_chats[chat_name] = st.session_state.messages.copy()
            st.success(f"✅ Chat saved as '{chat_name}'")

    # 🎤 Voice Input
    st.markdown("### 🎤 Voice Input")
    audio_file = st.audio_input("Click to speak", key="voice_input")
    
    if audio_file is not None:
        audio_bytes = audio_file.getvalue()
        if audio_bytes != st.session_state.last_audio:
            st.session_state.last_audio = audio_bytes
            with st.spinner("Transcribing your voice..."):
                voice_text = transcribe_audio(audio_bytes)
                if voice_text:
                    st.success(f"You said: {voice_text}")
                    st.session_state.pending_prompt = voice_text
                    st.rerun()

    # Chat Input
    prompt = st.chat_input("Ask AstraMind...")

    if "pending_prompt" in st.session_state and st.session_state.pending_prompt:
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
                play_text_to_speech(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

# =========================================================
# 3. DOCUMENTS (Upload & Auto Graph + Multi-Chart)
# =========================================================
elif page == "Documents":
    st.markdown("## 📄 Document Intelligence")
    if get_rag() is None: st.stop()
    
    uploaded_files = st.file_uploader(
        "Upload Documents (PDF, DOCX, TXT, CSV, Images)", 
        type=["pdf", "docx", "txt", "csv", "png", "jpg", "jpeg"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.indexed_files:
                if st.button(f"Index {file.name}", use_container_width=True):
                    try:
                        with st.spinner(f"Extracting text from {file.name}..."):
                            text = extract_text(file.name, file.getvalue(), get_gemini_client())
                            
                            if not text.strip():
                                st.error("No readable text found.")
                                continue
                                
                            chunks = split_document(text)
                            get_rag().add_chunks(file.name, chunks)
                            st.session_state.indexed_files.append(file.name)
                            st.success(f"Indexed {file.name} successfully!")
                            
                            st.markdown("---")
                            st.markdown(f"### 🕸️ Knowledge Graph for **{file.name}**")
                            
                            with st.spinner("Generating Knowledge Graph..."):
                                graph = build_graph([{"text": text}], gemini_client=get_gemini_client())
                                
                                if graph.number_of_nodes() > 0:
                                    stats = graph_statistics(graph)
                                    c1, c2, c3 = st.columns(3)
                                    c1.metric("Concepts", stats["concepts"])
                                    c2.metric("Relationships", stats["relationships"])
                                    c3.metric("Density", stats["density"])

                                    show_graph(graph)
                                    
                                    st.markdown("### 📊 Data Analysis")
                                    
                                    chart_type = st.selectbox(
                                        "Select Chart Type",
                                        ["Bar Chart", "Line Chart", "Area Chart", "Donut Chart", "Pie Chart", "Stacked Bar Chart", "Column Chart"],
                                        key=f"chart_{file.name}"
                                    )
                                    show_chart(graph, chart_type)
                                    
                                    tab1, tab2 = st.tabs(["⭐ Top Concepts", "🔗 Top Relationships"])
                                    
                                    with tab1:
                                        concepts_df = get_top_concepts(graph, limit=10)
                                        if concepts_df:
                                            st.dataframe(concepts_df, use_container_width=True)
                                    with tab2:
                                        rel_df = get_top_relationships(graph, limit=10)
                                        if rel_df:
                                            st.dataframe(rel_df, use_container_width=True)
                                else:
                                    st.warning("No concepts found in this document.")
                                    
                    except Exception as e: 
                        st.error(f"Error: {e}")
    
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
# 5. KNOWLEDGE GRAPH (Direct Upload + Multi-Chart)
# =========================================================
elif page == "Knowledge Graph":
    st.markdown("## 🕸️ Knowledge Graph")
    
    st.markdown("### 📁 Upload a File to Generate Graph")
    uploaded_file = st.file_uploader(
        "Upload CSV, PDF, or TXT to build a Knowledge Graph", 
        type=["csv", "pdf", "txt", "docx"], 
        key="kg_uploader"
    )
    
    if uploaded_file is not None:
        client = get_gemini_client()
        
        if client is None:
            st.error("AI Service is not connected.")
            st.stop()
            
        with st.spinner(f"Analyzing {uploaded_file.name} and building graph..."):
            text = extract_text(uploaded_file.name, uploaded_file.getvalue(), client)
            
            if not text.strip():
                st.warning("No readable text found in this file.")
            else:
                graph = build_graph([{"text": text}], gemini_client=client)
                
                if graph.number_of_nodes() > 0:
                    stats = graph_statistics(graph)
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Concepts", stats["concepts"])
                    col2.metric("Relationships", stats["relationships"])
                    col3.metric("Density", stats["density"])

                    st.markdown(f"""
                    <div style="background: #111424; padding: 15px; border-radius: 10px; border: 1px solid #3b82f6; color: #ffffff; margin-bottom: 20px; margin-top: 20px;">
                        <b style="color: #60a5fa;">Graph Summary:</b> {graph_summary(graph)}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    show_graph(graph)

                    st.divider()
                    st.markdown("### 📊 Data Analysis")
                    
                    chart_type = st.selectbox(
                        "Select Chart Type",
                        ["Bar Chart", "Line Chart", "Area Chart", "Donut Chart", "Pie Chart", "Stacked Bar Chart", "Column Chart"],
                        key="kg_chart"
                    )
                    show_chart(graph, chart_type)
                    
                    tab1, tab2 = st.tabs(["⭐ Top Concepts", "🔗 Top Relationships"])
                    
                    with tab1:
                        concepts_df = get_top_concepts(graph, limit=15)
                        if concepts_df:
                            st.dataframe(concepts_df, use_container_width=True)
                        else:
                            st.info("No concepts available.")
                            
                    with tab2:
                        rel_df = get_top_relationships(graph, limit=15)
                        if rel_df:
                            st.dataframe(rel_df, use_container_width=True)
                        else:
                            st.info("No relationships available.")
                            
                else:
                    st.warning("Could not extract concepts from this file.")
                    
    else:
        rag = get_rag()
        if rag and hasattr(rag, "documents") and rag.documents:
            st.info("Showing graph for previously indexed documents.")
            client = get_gemini_client()
            if client:
                graph = build_graph(rag.documents, gemini_client=client)
                stats = graph_statistics(graph)
                col1, col2, col3 = st.columns(3)
                col1.metric("Concepts", stats["concepts"])
                col2.metric("Relationships", stats["relationships"])
                col3.metric("Density", stats["density"])
                show_graph(graph)
                
                st.divider()
                st.markdown("### 📊 Data Analysis")
                chart_type = st.selectbox(
                    "Select Chart Type",
                    ["Bar Chart", "Line Chart", "Area Chart", "Donut Chart", "Pie Chart", "Stacked Bar Chart", "Column Chart"],
                    key="kg_chart_default"
                )
                show_chart(graph, chart_type)
        else:
            st.info("Please upload a file above to generate a Knowledge Graph.")

# =========================================================
# 6. CHAT HISTORY (Session State Based)
# =========================================================
elif page == "Chat History":
    st.markdown("## 🗂️ Chat History")
    
    if not st.session_state.saved_chats:
        st.info("No saved conversations found. Save a chat from AI Chat page.")
    else:
        st.markdown("### Saved Conversations")
        chat_names = list(st.session_state.saved_chats.keys())
        selected_chat = st.selectbox("Select a conversation", chat_names)
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📂 Load Conversation", use_container_width=True):
                st.session_state.messages = st.session_state.saved_chats[selected_chat].copy()
                st.session_state.selected_page = "AI Chat"
                st.rerun()
        with col2:
            if st.button("🗑️ Delete Conversation", use_container_width=True):
                del st.session_state.saved_chats[selected_chat]
                st.success("Conversation deleted.")
                st.rerun()

# =========================================================
# 7. SETTINGS
# =========================================================
elif page == "Settings":
    st.markdown("## ⚙️ Settings")
    st.write("**Model:**", GEMINI_MODEL)
    st.write("**API Status:**", "✅ Connected" if GEMINI_API_KEY else "❌ Missing")
