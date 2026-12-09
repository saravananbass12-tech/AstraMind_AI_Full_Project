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
    "selected_page": "Dashboard", # முதல் பக்கத்தை Dashboard ஆக அமைக்க
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# HELPER FUNCTIONS
# =========================================================

# மெனு மாற்றுவதற்கான Callback Function (Streamlit Error-ஐத் தவிர்க்க)
def change_page(page_name):
    st.session_state["selected_page"] = page_name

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


def display_page_header(title, description):
    st.markdown(
        f"""
        <div style="margin-bottom:25px;">
            <div class="hero-title" style="font-family: 'Orbitron'; color: #60a5fa; font-weight: 800;">{title}</div>
            <div class="subtitle" style="color: #94a3b8; font-size: 14px;">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("# 🧠 AstraMind AI")
    st.caption("AUTONOMOUS RESEARCH INTELLIGENCE")
    st.divider()

    # Sidebar மெனு
    st.radio(
        "Navigation",
        [
            "Dashboard",
            "AI Chat",
            "Documents",
            "Research Discovery",
            "Knowledge Graph",
            "Chat History",
            "Settings",
        ],
        key="selected_page",
    )

    st.divider()
    st.markdown("### ⚡ System Status")

    if st.session_state.chat_model is not None:
        st.success("AI Engine Connected")
    else:
        st.warning("AI Engine Not Initialized")

    st.caption(f"Model: {GEMINI_MODEL}")
    st.divider()
    st.caption("AstraMind AI | Version 1.0")


# =========================================================
# INITIALIZE AI RESOURCES
# =========================================================

# Sidebar-ல் எந்தப் பக்கம் தேர்ந்தெடுக்கப்பட்டுள்ளதோ அதை page மாறிக்கொள்ளும்
page = st.session_state.selected_page

if page != "Settings":
    initialize_resources()


# =========================================================
# 1. DASHBOARD (Neon Futuristic UI)
# =========================================================

if page == "Dashboard":
    
    # 1. முகப்பு பகுதி (Hero Section)
    st.markdown("""
    <div class="neon-card" style="padding: 0; overflow: hidden; position: relative;">
        <div style="padding: 25px 20px 20px 20px; position: relative; z-index: 2;">
            <h2 style="margin-bottom: 5px;">Welcome to <br><span style="font-size: 32px; color: #f8fafc;">AstraMind AI</span></h2>
            <p style="font-size: 12px; line-height: 1.4; color: #94a3b8;">
                An intelligent research assistant designed to analyze documents, 
                discover academic research and answer questions.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 2. System Status பார்
    ai_status_color = "#10b981" if get_chat_model() else "#ef4444"
    ai_status_text = "AI Engine Connected" if get_chat_model() else "AI Engine Offline"
    
    st.markdown(f"""
    <div class="status-bar">
        <div style="display: flex; align-items: center; gap: 10px;">
            <span class="status-dot" style="background-color: {ai_status_color}; box-shadow: 0 0 10px {ai_status_color};"></span>
            <div>
                <div style="font-size: 12px; font-weight: bold; color: #fff;">System Status</div>
                <div style="font-size: 11px; color: {ai_status_color};">{ai_status_text}</div>
            </div>
        </div>
        <div style="font-size: 11px; color: #94a3b8;">
            Model: {GEMINI_MODEL}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 3. Navigation பகுதி (கார்டுகள் வடிவில்)
    st.markdown("<h3 style='font-family: Orbitron; font-size: 16px; color: #60a5fa; margin-bottom: 15px;'>🧭 Navigation</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.button("📁\nDashboard", use_container_width=True, on_click=change_page, args=("Dashboard",))
    with col2:
        st.button("💬\nAI Chat", use_container_width=True, on_click=change_page, args=("AI Chat",))
    with col3:
        st.button("📄\nDocuments", use_container_width=True, on_click=change_page, args=("Documents",))

    col4, col5, col6, col7 = st.columns(4)
    with col4:
        st.button("🔍\nResearch", use_container_width=True, on_click=change_page, args=("Research Discovery",))
    with col5:
        st.button("🕸️\nGraph", use_container_width=True, on_click=change_page, args=("Knowledge Graph",))
    with col6:
        st.button("🕒\nHistory", use_container_width=True, on_click=change_page, args=("Chat History",))
    with col7:
        st.button("⚙️\nSettings", use_container_width=True, on_click=change_page, args=("Settings",))


# =========================================================
# 2. AI CHAT (Premium Neon UI)
# =========================================================

elif page == "AI Chat":
    
    # தலைப்பு பகுதி (Header)
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 25px;">
        <div style="font-size: 45px; filter: drop-shadow(0 0 15px #8b5cf6);">🧠</div>
        <div>
            <h1 style="margin: 0; font-family: 'Orbitron'; color: #fff; font-size: 26px; letter-spacing: 1px;">AI <span style="color: #8b5cf6;">Chat</span></h1>
            <p style="margin: 0; color: #94a3b8; font-size: 13px;">Interact with your intelligent AI research assistant.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if get_chat_model() is None:
        st.warning("AI service is not available. Check your API configuration.")
        st.stop()

    # Voice Input பகுதி (Neon Glowing Card)
    st.markdown("""
    <div class="chat-neon-card" style="text-align: center;">
        <div style="font-size: 24px; color: #fff; margin-bottom: 5px;">💬 Voice Input</div>
        <p style="color: #cbd5e1; font-size: 13px; margin-bottom: 20px;">Speak your question naturally...</p>
    </div>
    """, unsafe_allow_html=True)

    # Voice Recorder Button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        audio_bytes = audio_recorder(text="", icon_size="2x", key="recorder")
    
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
                st.success(f"நீங்கள் பேசியது: {voice_prompt}")
                st.session_state.pending_prompt = voice_prompt
                st.rerun()
        except Exception as e:
            st.error(f"Voice processing error: {e}")

    # "OR" Divider
    st.markdown("""
    <div style="display: flex; align-items: center; justify-content: center; gap: 15px; margin: 25px 0; color: #64748b; font-size: 12px; font-weight: bold;">
        <hr style="width: 30%; border-color: #334155; margin: 0;">
        OR
        <hr style="width: 30%; border-color: #334155; margin: 0;">
    </div>
    """, unsafe_allow_html=True)

    # Chat History
    display_chat_messages()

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
            with st.spinner("AstraMind AI is thinking..."):
                answer = generate_chat_response(prompt)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

    st.divider()
    
    # Save & Clear பட்டன்கள்
    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Save Current Chat", use_container_width=True):
            if st.session_state.messages:
                st.session_state.current_chat_name = f"Chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                save_current_chat()
            else:
                st.warning("There are no messages to save.")
    with col2:
        if st.button("🧹 Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # AI Ready Badge
    st.markdown("""
    <div style="text-align: center; margin-top: 30px; padding-bottom: 20px;">
        <div style="display: inline-flex; align-items: center; gap: 8px; background: rgba(16, 185, 129, 0.1); border: 1px solid #10b981; padding: 8px 20px; border-radius: 30px; box-shadow: 0 0 15px rgba(16, 185, 129, 0.3);">
            <span style="height: 10px; width: 10px; background-color: #10b981; border-radius: 50%; display: inline-block; box-shadow: 0 0 10px #10b981;"></span>
            <span style="color: #10b981; font-size: 13px; font-weight: 600;">AI Ready • Ask anything...</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 3. DOCUMENTS (Neon UI)
# =========================================================

elif page == "Documents":
    # தலைப்பு பகுதி (Hero)
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 20px;">
        <div style="font-size: 40px; filter: drop-shadow(0 0 10px #3b82f6);">📄</div>
        <div>
            <h1 style="margin: 0; font-family: Orbitron; color: #fff; font-size: 24px;">Document <span style="color: #3b82f6;">Intelligence</span></h1>
            <p style="margin: 0; color: #94a3b8; font-size: 12px;">Upload, index and ask questions about your documents.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if get_rag() is None:
        st.warning("RAG service is unavailable.")
        st.stop()

    # Upload பகுதி (Neon Card)
    st.markdown("""
    <div class="neon-card" style="padding: 20px; text-align: center; border-color: #3b82f6;">
        <h3 style="color: #fff; font-size: 18px; margin-bottom: 5px;">Upload Documents</h3>
        <p style="color: #94a3b8; font-size: 12px; margin-bottom: 15px;">Upload PDF, DOCX, TXT or CSV files</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Drag & Drop your files here",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name in st.session_state.indexed_files:
                continue

            if st.button(f"📥 Index {uploaded_file.name}", key=f"index_{uploaded_file.name}", use_container_width=True):
                try:
                    with st.spinner("Extracting document content..."):
                        file_data = uploaded_file.getvalue()
                        extracted_text = extract_text(uploaded_file.name, file_data)

                        if not extracted_text.strip():
                            st.error("No readable text found in this document.")
                            continue

                        chunks = split_document(extracted_text)
                        if not chunks:
                            st.error("Unable to create document chunks.")
                            continue

                        with st.spinner("Creating embeddings and indexing..."):
                            get_rag().add_chunks(uploaded_file.name, chunks)

                        st.session_state.indexed_files.append(uploaded_file.name)
                        st.success(f"{uploaded_file.name} indexed successfully. Chunks: {len(chunks)}")
                except Exception as error:
                    st.error(f"Document indexing error: {error}")

    # Q&A பகுதி (Neon Card)
    st.markdown("""
    <div class="neon-card" style="padding: 20px; margin-top: 20px; border-color: #8b5cf6;">
        <h3 style="color: #fff; font-size: 18px; margin-bottom: 5px;">Document Question Answering</h3>
        <p style="color: #94a3b8; font-size: 12px; margin-bottom: 15px;">Ask a question about your indexed documents.</p>
    </div>
    """, unsafe_allow_html=True)

    question = st.text_input("Ask a question", placeholder="Example: Summarize the uploaded document.", label_visibility="collapsed")

    if st.button("🔍 Search Documents", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Searching document knowledge..."):
                    results = get_rag().search(question, top_k=5)

                    if not results:
                        st.warning("No matching document information found.")
                    else:
                        answer = answer_with_context(get_chat_model(), question, results)
                        st.markdown("<h3 style='color: #3b82f6;'>🤖 AI Answer</h3>", unsafe_allow_html=True)
                        st.info(extract_ai_text(answer))
                        
                        with st.expander("📌 Retrieved Sources"):
                            for index, result in enumerate(results):
                                source = get_value(result, "source", get_value(result, "file_name", "Document"))
                                content = get_value(result, "text", get_value(result, "content", str(result)))
                                st.markdown(f"**Source {index + 1}: {source}**")
                                st.write(content)
            except Exception as error:
                st.error(f"Document Q&A error: {error}")


# =========================================================
# 4. RESEARCH DISCOVERY
# =========================================================

elif page == "Research Discovery":
    display_page_header("🔬 Research Discovery", "Discover academic papers and generate AI research reports.")

    if get_gemini_client() is None:
        st.warning("Gemini service is unavailable.")
        st.stop()

    research_tab1, research_tab2 = st.tabs(["AI Research Report", "Academic Paper Search"])

    with research_tab1:
        st.markdown("### Generate Research Report")
        report_topic = st.text_input("Enter research topic", placeholder="Example: Generative AI in Healthcare")

        if st.button("🚀 Generate Research Report", use_container_width=True):
            if not report_topic.strip():
                st.warning("Please enter a research topic.")
            else:
                try:
                    with st.spinner("Generating research report..."):
                        result = research_topic(get_gemini_client(), report_topic.strip())
                    st.markdown("### 📑 Research Report")
                    st.markdown(extract_ai_text(result))
                except Exception as error:
                    st.error(f"Research report error: {error}")

    with research_tab2:
        st.markdown("### Search Academic Papers")
        search_query = st.text_input("Research keyword", placeholder="Example: Machine Learning", key="academic_search")
        source_option = st.selectbox("Select research source", ["arXiv", "Semantic Scholar"])

        if st.button("🔍 Search Research Papers", use_container_width=True):
            if not search_query.strip():
                st.warning("Please enter a search keyword.")
            else:
                try:
                    with st.spinner("Searching academic papers..."):
                        if source_option == "arXiv":
                            papers = search_arxiv(search_query, max_results=8)
                        else:
                            papers = search_semantic_scholar(search_query, limit=8)

                    if not papers:
                        st.info("No research papers found.")
                    else:
                        st.success(f"Found {len(papers)} research papers.")
                        for index, paper in enumerate(papers):
                            title = get_value(paper, "title", "Untitled Research")
                            authors = get_value(paper, "authors", "Unknown authors")
                            summary = get_value(paper, "summary", "No summary available.")
                            url = get_value(paper, "url", "")
                            year = get_value(paper, "year", "N/A")

                            with st.expander(f"{index + 1}. {title}"):
                                st.write("**Authors:**", authors)
                                st.write("**Year:**", year)
                                st.write("**Abstract:**")
                                st.write(summary)
                                if url:
                                    st.markdown(f"[Open Research Paper]({url})")
                except Exception as error:
                    st.error(f"Research search error: {error}")


# =========================================================
# 5. KNOWLEDGE GRAPH
# =========================================================

elif page == "Knowledge Graph":
    display_page_header("🕸️ Knowledge Graph", "Explore concepts and relationships extracted from indexed documents.")

    rag = get_rag()
    if rag is None:
        st.warning("RAG service is unavailable.")
        st.stop()

    documents = getattr(rag, "documents", [])
    if not isinstance(documents, list) or not documents:
        st.info("No indexed documents found. Upload and index documents first.")
    else:
        try:
            graph = build_graph(documents)
            st.session_state.knowledge_graph = graph
            stats = graph_statistics(graph)

            st.markdown("### 📊 Graph Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Concepts", stats["concepts"])
            with col2:
                st.metric("Relationships", stats["relationships"])
            with col3:
                st.metric("Components", stats["components"])
            with col4:
                st.metric("Graph Density", stats["density"])

            st.info(graph_summary(graph))
            st.divider()
            st.markdown("### 🌐 Knowledge Network")
            show_graph(graph)
            st.divider()

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### ⭐ Top Concepts")
                concepts = get_top_concepts(graph, limit=10)
                if concepts:
                    st.dataframe(concepts, use_container_width=True)
                else:
                    st.info("No concepts available.")

            with col2:
                st.markdown("### 🔗 Top Relationships")
                relationships = get_top_relationships(graph, limit=10)
                if relationships:
                    st.dataframe(relationships, use_container_width=True)
                else:
                    st.info("No relationships available.")

            graph_data = {
                "nodes": [{"id": node, "frequency": data.get("frequency", 0)} for node, data in graph.nodes(data=True)],
                "edges": [{"source": source, "target": target, "weight": data.get("weight", 1)} for source, target, data in graph.edges(data=True)],
            }

            st.download_button(
                "⬇️ Download Knowledge Graph JSON",
                data=json.dumps(graph_data, indent=4),
                file_name="astramind_knowledge_graph.json",
                mime="application/json",
                use_container_width=True,
            )
        except Exception as error:
            st.error(f"Knowledge Graph error: {error}")


# =========================================================
# 6. CHAT HISTORY
# =========================================================

elif page == "Chat History":
    display_page_header("🗂️ Chat History", "View, load and continue your saved AI conversations.")

    try:
        chat_files = list_chats()
        if not chat_files:
            st.info("No saved conversations found.")
        else:
            st.markdown("### Saved Conversations")
            selected_file = st.selectbox("Select a conversation", chat_files)

            col1, col2 = st.columns(2)
            with col1:
                if st.button("📂 Load Conversation", use_container_width=True):
                    try:
                        loaded_messages = load_chat(selected_file)
                        if not isinstance(loaded_messages, list):
                            raise ValueError("Invalid chat history format.")

                        valid_messages = []
                        for message in loaded_messages:
                            if not isinstance(message, dict):
                                continue
                            role = message.get("role", "assistant")
                            content = message.get("content", "")
                            if role not in ["user", "assistant"]:
                                continue
                            valid_messages.append({"role": role, "content": str(content)})

                        st.session_state.messages = valid_messages
                        st.session_state.selected_history = selected_file
                        st.success("Conversation loaded successfully.")
                    except Exception as error:
                        st.error(f"Unable to load conversation: {error}")

            with col2:
                if st.button("🔄 Refresh History", use_container_width=True):
                    st.rerun()

            st.divider()
            st.markdown("### Conversation Preview")
            try:
                preview_messages = load_chat(selected_file)
                if isinstance(preview_messages, list):
                    for message in preview_messages:
                        if not isinstance(message, dict):
                            continue
                        role = message.get("role", "assistant")
                        content = message.get("content", "")
                        if role not in ["user", "assistant"]:
                            role = "assistant"
                        with st.chat_message(role):
                            st.markdown(str(content))
            except Exception as error:
                st.error(f"Preview error: {error}")

            st.divider()
            if st.button("💬 Continue in AI Chat", use_container_width=True):
                st.session_state.selected_page = "AI Chat"
                st.rerun()
    except Exception as error:
        st.error(f"Chat history error: {error}")


# =========================================================
# 7. SETTINGS
# =========================================================

elif page == "Settings":
    display_page_header("⚙️ Settings", "Application configuration and system information.")

    st.markdown("### 🔑 AI Configuration")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**AI Model**")
        st.code(GEMINI_MODEL)
        st.markdown("**API Key Status**")
        if GEMINI_API_KEY:
            st.success("API key configured")
        else:
            st.error("API key missing")

    with col2:
        from backend.config import (GEMINI_EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP)
        st.markdown("**Embedding Model**")
        st.code(GEMINI_EMBEDDING_MODEL)
        st.markdown("**Chunk Size**")
        st.code(str(CHUNK_SIZE))
        st.markdown("**Chunk Overlap**")
        st.code(str(CHUNK_OVERLAP))

    st.divider()
    st.markdown("### 📁 Project Information")
    st.write("**Application:** AstraMind AI")
    st.write("**Platform:** Streamlit")
    st.write("**AI Provider:** Google Gemini")
    st.write("**Architecture:** Retrieval Augmented Generation")
    st.write("**Vector Storage:** Local JSON Vector Database")
    st.write("**Research Sources:** arXiv and Semantic Scholar")

    st.divider()
    st.markdown("### 🔌 Connection Status")
    if st.session_state.chat_model is not None:
        st.success("Gemini AI: Connected")
    else:
        st.warning("Gemini AI: Not initialized")

    if st.session_state.rag_resource is not None:
        st.success("Local RAG: Initialized")
    else:
        st.warning("Local RAG: Not initialized")


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div style="
    text-align:center;
    padding:25px 0 10px 0;
    color:#64748b;
    border-top:1px solid #263247;
    margin-top:40px;
">
    <p>
        🧠 <b>AstraMind AI</b> | Autonomous Research Intelligence
    </p>
    <p style="font-size:12px;">
        Powered by Google Gemini • Streamlit • RAG
    </p>
</div>
""", unsafe_allow_html=True)
