import os
import json
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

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
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

.stApp {
    background: #0b1020;
    color: #f1f5f9;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] h1 {
    color: #60a5fa;
}

h1, h2, h3 {
    color: #f8fafc;
}

p, label, span {
    color: #cbd5e1;
}

div[data-testid="stMetric"] {
    background: #151f33;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263247;
}

.stButton button {
    border-radius: 8px;
    border: 1px solid #334155;
    background: #1d4ed8;
    color: white;
    font-weight: 600;
}

.stButton button:hover {
    background: #2563eb;
    color: white;
    border-color: #60a5fa;
}

.stTextInput input,
.stTextArea textarea {
    background: #111827;
    color: white;
    border: 1px solid #334155;
    border-radius: 8px;
}

.stSelectbox div[data-baseweb="select"] {
    background: #111827;
}

.card {
    background: #151f33;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #263247;
    margin-bottom: 15px;
}

.subtitle {
    color: #94a3b8;
    font-size: 14px;
}

.hero-title {
    font-size: 36px;
    font-weight: 800;
    color: #60a5fa;
}

.small-label {
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)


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
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_value(item, key, default=""):
    """
    Safely get a value from a dictionary or object.
    Avoids .get() errors when item is not a dictionary.
    """
    if isinstance(item, dict):
        return item.get(key, default)

    return getattr(item, key, default)


def extract_ai_text(response):
    """Extract readable text from Gemini or LangChain responses."""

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
    """Initialize Gemini, embeddings and local RAG."""

    if st.session_state.chat_model is not None:
        return True

    if not GEMINI_API_KEY:
        st.error(
            "Gemini API key is missing. "
            "Please configure GEMINI_API_KEY in your .env file."
        )
        return False

    try:
        with st.spinner("Connecting to AstraMind AI services..."):

            (
                chat_model,
                embeddings,
                gemini_client,
                rag,
            ) = get_resources(GEMINI_API_KEY)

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
    """Generate a normal AI chat response."""

    try:
        response = get_chat_model().invoke(question)
        return extract_ai_text(response)

    except Exception as error:
        return f"AI response error: {error}"


def display_page_header(title, description):
    st.markdown(
        f"""
        <div style="margin-bottom:25px;">
            <div class="hero-title">{title}</div>
            <div class="subtitle">{description}</div>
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

    page = st.radio(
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

if page != "Settings":
    initialize_resources()


# =========================================================
# 1. DASHBOARD
# =========================================================

if page == "Dashboard":

    display_page_header(
        "🧠 AstraMind AI",
        "Autonomous Research Intelligence Platform",
    )

    st.markdown("""
    <div class="card">
        <h2>Welcome to AstraMind AI</h2>
        <p>
        An intelligent research assistant designed to analyze documents,
        discover academic research, answer questions and visualize
        knowledge connections.
        </p>
    </div>
    """, unsafe_allow_html=True)

    rag = get_rag()

    document_count = 0
    chunk_count = 0

    if rag is not None:

        documents = getattr(rag, "documents", [])

        if isinstance(documents, list):
            chunk_count = len(documents)

            document_names = set()

            for doc in documents:
                filename = get_value(doc, "source", )

                if filename is None:
                    filename = get_value(doc, "file_name", )

                if filename:
                    document_names.add(str(filename))

            document_count = len(document_names)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Documents", document_count)

    with col2:
        st.metric("Indexed Chunks", chunk_count)

    with col3:
        st.metric(
            "Chat Messages",
            len(st.session_state.messages),
        )

    with col4:
        st.metric(
            "AI Status",
            "Online" if get_chat_model() is not None else "Offline",
        )

    st.divider()

    st.subheader("🚀 Platform Features")

    feature_cols = st.columns(3)

    features = [
        ("💬 AI Chat", "Ask questions and receive AI-powered answers."),
        ("📄 Document Q&A", "Upload documents and query their content."),
        ("🔍 Research Discovery", "Discover academic papers and research."),
        ("🕸️ Knowledge Graph", "Visualize concepts and relationships."),
        ("🗂️ Chat History", "Save and access previous conversations."),
        ("⚙️ Settings", "View application configuration."),
    ]

    for index, (title, description) in enumerate(features):

        with feature_cols[index % 3]:
            st.markdown(
                f"""
                <div class="card">
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================================================
# 2. AI CHAT
# =========================================================

elif page == "AI Chat":

    display_page_header(
        "💬 AI Chat",
        "Interact with your intelligent AI research assistant.",
    )

    if get_chat_model() is None:
        st.warning("AI service is not available. Check your API configuration.")
        st.stop()

    col1, col2 = st.columns([4, 1])

    with col1:
        st.text_input(
            "Conversation name",
            key="current_chat_name",
        )

    with col2:
        if st.button("🗑️ New Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.divider()

    st.markdown("### Suggested Questions")

    suggestions = [
        "Explain Artificial Intelligence.",
        "What is Retrieval Augmented Generation?",
        "Explain Machine Learning with examples.",
        "What are the latest AI research trends?",
    ]

    suggestion_cols = st.columns(2)

    for index, suggestion in enumerate(suggestions):

        with suggestion_cols[index % 2]:

            if st.button(
                suggestion,
                key=f"suggestion_{index}",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = suggestion
                st.rerun()

    st.divider()

    display_chat_messages()

    prompt = st.chat_input("Ask AstraMind AI anything...")

    if st.session_state.pending_prompt:

        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("AstraMind AI is thinking..."):

                answer = generate_chat_response(prompt)

                st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
        })

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        if st.button("💾 Save Current Chat", use_container_width=True):
            if st.session_state.messages:
                save_current_chat()
            else:
                st.warning("There are no messages to save.")

    with col2:
        if st.button("🧹 Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# =========================================================
# 3. DOCUMENTS
# =========================================================

elif page == "Documents":

    display_page_header(
        "📄 Document Intelligence",
        "Upload, index and ask questions about your documents.",
    )

    if get_rag() is None:
        st.warning("RAG service is unavailable.")
        st.stop()

    st.markdown("### Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT or CSV files",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            if uploaded_file.name in st.session_state.indexed_files:
                continue

            if st.button(
                f"📥 Index {uploaded_file.name}",
                key=f"index_{uploaded_file.name}",
            ):

                try:
                    with st.spinner("Extracting document content..."):

                        file_data = uploaded_file.getvalue()

                        extracted_text = extract_text(
                            uploaded_file.name,
                            file_data,
                        )

                        if not extracted_text.strip():
                            st.error("No readable text found in this document.")
                            continue

                        chunks = split_document(extracted_text)

                        if not chunks:
                            st.error("Unable to create document chunks.")
                            continue

                        with st.spinner("Creating embeddings and indexing..."):

                            get_rag().add_chunks(
                                uploaded_file.name,
                                chunks,
                            )

                        st.session_state.indexed_files.append(
                            uploaded_file.name
                        )

                        st.success(
                            f"{uploaded_file.name} indexed successfully. "
                            f"Chunks: {len(chunks)}"
                        )

                except Exception as error:
                    st.error(f"Document indexing error: {error}")

    st.divider()

    st.markdown("### 📚 Document Question Answering")

    question = st.text_input(
        "Ask a question about your indexed documents",
        placeholder="Example: Summarize the uploaded document.",
    )

    if st.button("🔍 Search Documents", use_container_width=True):

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            try:
                with st.spinner("Searching document knowledge..."):

                    results = get_rag().search(
                        question,
                        top_k=5,
                    )

                    if not results:
                        st.warning(
                            "No matching document information found."
                        )

                    else:

                        answer = answer_with_context(
                            get_chat_model(),
                            question,
                            results,
                        )

                        st.markdown("### 🤖 AI Answer")
                        st.markdown(extract_ai_text(answer))

                        st.markdown("### 📌 Retrieved Sources")

                        for index, result in enumerate(results):

                            source = get_value(
                                result,
                                "source",
                                get_value(result, "file_name", "Document"),
                            )

                            content = get_value(
                                result,
                                "text",
                                get_value(result, "content", str(result)),
                            )

                            with st.expander(
                                f"Source {index + 1}: {source}"
                            ):
                                st.write(content)

            except Exception as error:
                st.error(f"Document Q&A error: {error}")


# =========================================================
# 4. RESEARCH DISCOVERY
# =========================================================

elif page == "Research Discovery":

    display_page_header(
        "🔬 Research Discovery",
        "Discover academic papers and generate AI research reports.",
    )

    if get_gemini_client() is None:
        st.warning("Gemini service is unavailable.")
        st.stop()

    research_tab1, research_tab2 = st.tabs([
        "AI Research Report",
        "Academic Paper Search",
    ])

    # -----------------------------------------------------
    # AI RESEARCH REPORT
    # -----------------------------------------------------

    with research_tab1:

        st.markdown("### Generate Research Report")

        report_topic = st.text_input(
            "Enter research topic",
            placeholder="Example: Generative AI in Healthcare",
        )

        if st.button(
            "🚀 Generate Research Report",
            use_container_width=True,
        ):

            if not report_topic.strip():
                st.warning("Please enter a research topic.")

            else:

                try:
                    with st.spinner("Generating research report..."):

                        result = research_topic(
                            get_gemini_client(),
                            report_topic.strip(),
                        )

                    st.markdown("### 📑 Research Report")
                    st.markdown(extract_ai_text(result))

                except Exception as error:
                    st.error(f"Research report error: {error}")

    # -----------------------------------------------------
    # ACADEMIC PAPER SEARCH
    # -----------------------------------------------------

    with research_tab2:

        st.markdown("### Search Academic Papers")

        search_query = st.text_input(
            "Research keyword",
            placeholder="Example: Machine Learning",
            key="academic_search",
        )

        source_option = st.selectbox(
            "Select research source",
            [
                "arXiv",
                "Semantic Scholar",
            ],
        )

        if st.button(
            "🔍 Search Research Papers",
            use_container_width=True,
        ):

            if not search_query.strip():
                st.warning("Please enter a search keyword.")

            else:

                try:

                    with st.spinner("Searching academic papers..."):

                        if source_option == "arXiv":
                            papers = search_arxiv(
                                search_query,
                                max_results=8,
                            )

                        else:
                            papers = search_semantic_scholar(
                                search_query,
                                limit=8,
                            )

                    if not papers:
                        st.info("No research papers found.")

                    else:

                        st.success(
                            f"Found {len(papers)} research papers."
                        )

                        for index, paper in enumerate(papers):

                            title = get_value(
                                paper,
                                "title",
                                "Untitled Research",
                            )

                            authors = get_value(
                                paper,
                                "authors",
                                "Unknown authors",
                            )

                            summary = get_value(
                                paper,
                                "summary",
                                "No summary available.",
                            )

                            url = get_value(
                                paper,
                                "url",
                                "",
                            )

                            year = get_value(
                                paper,
                                "year",
                                "N/A",
                            )

                            with st.expander(
                                f"{index + 1}. {title}"
                            ):

                                st.write("**Authors:**", authors)
                                st.write("**Year:**", year)
                                st.write("**Abstract:**")
                                st.write(summary)

                                if url:
                                    st.markdown(
                                        f"[Open Research Paper]({url})"
                                    )

                except Exception as error:
                    st.error(f"Research search error: {error}")


# =========================================================
# 5. KNOWLEDGE GRAPH
# =========================================================

elif page == "Knowledge Graph":

    display_page_header(
        "🕸️ Knowledge Graph",
        "Explore concepts and relationships extracted from indexed documents.",
    )

    rag = get_rag()

    if rag is None:
        st.warning("RAG service is unavailable.")
        st.stop()

    documents = getattr(rag, "documents", [])

    if not isinstance(documents, list) or not documents:

        st.info(
            "No indexed documents found. "
            "Upload and index documents first."
        )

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

                concepts = get_top_concepts(
                    graph,
                    limit=10,
                )

                if concepts:
                    st.dataframe(
                        concepts,
                        use_container_width=True,
                    )
                else:
                    st.info("No concepts available.")

            with col2:

                st.markdown("### 🔗 Top Relationships")

                relationships = get_top_relationships(
                    graph,
                    limit=10,
                )

                if relationships:
                    st.dataframe(
                        relationships,
                        use_container_width=True,
                    )
                else:
                    st.info("No relationships available.")

            graph_data = nx_graph_data = {
                "nodes": [
                    {
                        "id": node,
                        "frequency": data.get("frequency", 0),
                    }
                    for node, data in graph.nodes(data=True)
                ],
                "edges": [
                    {
                        "source": source,
                        "target": target,
                        "weight": data.get("weight", 1),
                    }
                    for source, target, data in graph.edges(data=True)
                ],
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

    display_page_header(
        "🗂️ Chat History",
        "View, load and continue your saved AI conversations.",
    )

    try:

        chat_files = list_chats()

        if not chat_files:

            st.info("No saved conversations found.")

        else:

            st.markdown("### Saved Conversations")

            selected_file = st.selectbox(
                "Select a conversation",
                chat_files,
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "📂 Load Conversation",
                    use_container_width=True,
                ):

                    try:

                        loaded_messages = load_chat(selected_file)

                        if not isinstance(loaded_messages, list):
                            raise ValueError(
                                "Invalid chat history format."
                            )

                        valid_messages = []

                        for message in loaded_messages:

                            if not isinstance(message, dict):
                                continue

                            role = message.get("role", "assistant")
                            content = message.get("content", "")

                            if role not in ["user", "assistant"]:
                                continue

                            valid_messages.append({
                                "role": role,
                                "content": str(content),
                            })

                        st.session_state.messages = valid_messages
                        st.session_state.selected_history = selected_file

                        st.success("Conversation loaded successfully.")

                    except Exception as error:
                        st.error(f"Unable to load conversation: {error}")

            with col2:

                if st.button(
                    "🔄 Refresh History",
                    use_container_width=True,
                ):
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

            if st.button("💬 Continue in AI Chat"):

                st.session_state.selected_page = "AI Chat"
                st.rerun()

    except Exception as error:
        st.error(f"Chat history error: {error}")


# =========================================================
# 7. SETTINGS
# =========================================================

elif page == "Settings":

    display_page_header(
        "⚙️ Settings",
        "Application configuration and system information.",
    )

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

        from backend.config import (
            GEMINI_EMBEDDING_MODEL,
            CHUNK_SIZE,
            CHUNK_OVERLAP,
        )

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
        🧠 <b>AstraMind AI</b> |
        Autonomous Research Intelligence
    </p>
    <p style="font-size:12px;">
        Powered by Google Gemini • Streamlit • RAG
    </p>
</div>
""", unsafe_allow_html=True)
