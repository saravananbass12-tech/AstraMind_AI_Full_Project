# =========================================================
# 1. DASHBOARD (Neon Futuristic UI)
# =========================================================

if page == "Dashboard":
    
    # 1. முகப்பு பகுதி (Hero Section)
    st.markdown("""
    <div class="neon-card" style="padding: 0; overflow: hidden; position: relative;">
        <!-- ரோபோ படத்தை இங்கே சேர்க்கலாம் (உங்கள் frontend ஃபோல்டரில் robot.png இருந்தால்) -->
        <!-- <img src="app/static/robot.png" style="width: 40%; position: absolute; left: -10px; bottom: -10px;"> -->
        <div style="padding: 25px 20px 20px 20px; position: relative; z-index: 2;">
            <h2 style="margin-bottom: 5px;">Welcome to <br><span style="font-size: 32px; color: #f8fafc;">AstraMind AI</span></h2>
            <p style="font-size: 12px; line-height: 1.4;">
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
        if st.button("📁\nDashboard", use_container_width=True):
            st.session_state.selected_page = "Dashboard"
            st.rerun()
    with col2:
        if st.button("💬\nAI Chat", use_container_width=True):
            st.session_state.selected_page = "AI Chat"
            st.rerun()
    with col3:
        if st.button("📄\nDocuments", use_container_width=True):
            st.session_state.selected_page = "Documents"
            st.rerun()

    col4, col5, col6, col7 = st.columns(4)
    with col4:
        if st.button("🔍\nResearch", use_container_width=True):
            st.session_state.selected_page = "Research Discovery"
            st.rerun()
    with col5:
        if st.button("🕸️\nGraph", use_container_width=True):
            st.session_state.selected_page = "Knowledge Graph"
            st.rerun()
    with col6:
        if st.button("🕒\nHistory", use_container_width=True):
            st.session_state.selected_page = "Chat History"
            st.rerun()
    with col7:
        if st.button("⚙️\nSettings", use_container_width=True):
            st.session_state.selected_page = "Settings"
            st.rerun()