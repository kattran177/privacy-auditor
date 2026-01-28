import os
import streamlit as st
import requests

from utils.processor import process_pdf_to_chroma
from utils.auditor import run_audit, chat_with_document

APP_TITLE = "Privacy-First Document Auditor"


def check_ollama_status():
    """Check if Ollama is running and return available models."""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code == 200:
            models = [m.get("name", "") for m in r.json().get("models", [])]
            return True, ", ".join(sorted(set(models)))
    except Exception:
        pass
    return False, ""


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="🔒")
    st.title(f"🔒 {APP_TITLE}")

    # Sidebar
    with st.sidebar:
        st.header("🔧 System Status")
        ok, models = check_ollama_status()
        if ok:
            st.success("✅ Ollama is running")
            if models:
                st.caption(f"Models: {models}")
        else:
            st.error("❌ Ollama not reachable")
            st.info("Install from https://ollama.com and ensure service is running")

        st.markdown("---")
        st.subheader("📁 Drop Zone")
        uploaded_file = st.file_uploader(
            "Upload PDF Document", 
            type=["pdf"], 
            accept_multiple_files=False,
            help="Upload a PDF to analyze for privacy risks"
        )

    # Main tabs
    tab1, tab2 = st.tabs(["📊 Audit Report", "💬 Interactive Chat"])

    # Process uploaded file
    if uploaded_file is not None:
        temp_dir = os.path.join(os.getcwd(), "_uploads")
        os.makedirs(temp_dir, exist_ok=True)
        file_path = os.path.join(temp_dir, uploaded_file.name)
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("🔄 Processing PDF and updating vector store..."):
            try:
                n_chunks = process_pdf_to_chroma(file_path)
                st.sidebar.success(f"✅ Indexed {n_chunks} chunks into ChromaDB")
            except ValueError as ve:
                st.sidebar.error(f"❌ {ve}")
            except Exception as e:
                st.sidebar.error(f"❌ Unexpected error: {e}")

    # Audit Report Tab
    with tab1:
        st.subheader("🔍 Run Privacy Audit")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            category = st.selectbox(
                "Audit Category", 
                ["Legal", "Medical", "SneakyClause", "AnomalyMedical"], 
                index=0,
                help="Choose the type of document analysis (SneakyClause=contract red flags, AnomalyMedical=report anomalies)"
            )
        
        with col2:
            audit_focus = st.text_input(
                "Audit Focus (optional)",
                placeholder="e.g., Focus on indemnification and termination language"
            )
            if st.button("🚀 Start Audit", type="primary", use_container_width=True):
                if not ok:
                    st.error("❌ Cannot run audit: Ollama is not running")
                else:
                    with st.spinner("🧠 Running DeepSeek R1 analysis..."):
                        try:
                            result = run_audit(category, question=(audit_focus.strip() or None))
                            
                            # Always show raw response option for debugging
                            if st.checkbox("🔍 Show Raw Response (Debug)", key="debug_raw"):
                                with st.expander("🔧 Raw Model Response", expanded=False):
                                    st.code(result.get("raw_response", "No response"), language="text")
                            
                            # Display thinking process
                            if result.get("thinking"):
                                with st.expander("🧠 AI Thought Process", expanded=True):
                                    st.markdown(result["thinking"])
                            else:
                                st.warning("⚠️ No thinking process extracted - check raw response above")
                            
                            # Display main report
                            if result.get("report"):
                                st.markdown("### 📋 Audit Findings")
                                st.markdown(result["report"])
                            else:
                                st.warning("⚠️ No findings generated")
                                
                        except Exception as e:
                            st.error(f"❌ Audit failed: {e}")

    # Interactive Chat Tab
    with tab2:
        st.subheader("💬 Interactive Chat")
        
        # Initialize chat history
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        
        # Display chat history
        for i, (question, answer) in enumerate(st.session_state.chat_history):
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                st.write(answer)
        
        # Chat input
        if question := st.chat_input("Ask a question about the document..."):
            if not ok:
                st.error("❌ Cannot chat: Ollama is not running")
            else:
                # Add user question to chat
                with st.chat_message("user"):
                    st.write(question)
                
                # Get AI response
                with st.chat_message("assistant"):
                    with st.spinner("🤔 Thinking..."):
                        try:
                            answer = chat_with_document(question)
                            st.write(answer)
                            
                            # Add to chat history
                            st.session_state.chat_history.append((question, answer))
                            
                        except Exception as e:
                            error_msg = f"❌ Error: {str(e)}"
                            st.error(error_msg)
                            st.session_state.chat_history.append((question, error_msg))
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()


if __name__ == "__main__":
    main()
