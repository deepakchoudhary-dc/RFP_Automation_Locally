import os
import sys
import time
import json
import datetime
import pandas as pd
import streamlit as st

# Import our backend modules
from setup import check_ollama_running, get_installed_models, pull_model_if_missing
from ingestion import LocalKnowledgeBase
from parser import extract_rfp_questions
from generator import RFPResponseEngine

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Local RFP Automation Suite",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS to construct a modern, premium dark glassmorphism dashboard
st.markdown("""
<style>
    /* Global Background and Typography */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600&display=swap');
    
    .stApp {
        background-color: #0b0d16;
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, .stHeader {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 50%, #1d4ed8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    /* SideBar Styling Overrides */
    section[data-testid="stSidebar"] {
        background-color: #0f1322 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Glassmorphic Container Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.35);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(96, 165, 250, 0.3);
    }
    
    /* Custom Glowing Connection Badges */
    .pulse-green {
        display: inline-block;
        width: 10px;
        height: 10px;
        background-color: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 10px #10b981;
        animation: pulse 2s infinite;
        margin-right: 8px;
    }
    .pulse-red {
        display: inline-block;
        width: 10px;
        height: 10px;
        background-color: #ef4444;
        border-radius: 50%;
        box-shadow: 0 0 10px #ef4444;
        margin-right: 8px;
    }
    
    @keyframes pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    
    /* Interactive Button Enhancements */
    div.stButton > button {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        padding: 8px 24px !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25) !important;
        transition: all 0.25s ease-in-out !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.45) !important;
        border-color: rgba(255, 255, 255, 0.2) !important;
    }
    
    /* Form input & text area tweaks */
    div[data-baseweb="textarea"] {
        background-color: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 8px !important;
        color: #e2e8f0 !important;
    }
    
    /* Metric styling */
    div[data-testid="stMetricValue"] {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        color: #60a5fa;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# STATE INITIALIZATION
# ==============================================================================
if "extracted_questions" not in st.session_state:
    st.session_state.extracted_questions = []
if "draft_responses" not in st.session_state:
    st.session_state.draft_responses = {}
if "selected_rfp_filename" not in st.session_state:
    st.session_state.selected_rfp_filename = "No file parsed"
if "ingested_files_log" not in st.session_state:
    st.session_state.ingested_files_log = []

# Cached function to instantiate the knowledge base
@st.cache_resource(show_spinner="Initializing RAG vector database...")
def load_kb_resource(persist_dir, embed_model):
    return LocalKnowledgeBase(persist_dir=persist_dir, embed_model=embed_model)

# ==============================================================================
# SIDEBAR: SYSTEM MONITORING
# ==============================================================================
st.sidebar.markdown("<h2 style='margin-top:0;'>System Status</h2>", unsafe_allow_html=True)

# Check if Ollama is running
ollama_online = check_ollama_running()

if ollama_online:
    st.sidebar.markdown('<div><span class="pulse-green"></span><span style="font-weight:600; color:#10b981;">Ollama Service Active</span></div>', unsafe_allow_html=True)
    import ollama
    client = ollama.Client()
    installed_models = get_installed_models(client)
else:
    st.sidebar.markdown('<div><span class="pulse-red"></span><span style="font-weight:600; color:#ef4444;">Ollama Disconnected</span></div>', unsafe_allow_html=True)
    installed_models = []

st.sidebar.divider()

# Model Picker config
st.sidebar.subheader("Model Configuration")
gen_model_default = "gemma4:e4b"
embed_model_default = "nomic-embed-text"

selected_gen_model = st.sidebar.selectbox(
    "Generation LLM",
    options=installed_models if installed_models else [gen_model_default],
    index=0 if gen_model_default in installed_models or not installed_models else installed_models.index(gen_model_default)
)

selected_embed_model = st.sidebar.text_input(
    "Embedding Model",
    value=embed_model_default
)

st.sidebar.divider()

# Action buttons for model maintenance
if ollama_online:
    st.sidebar.subheader("Model Manager")
    pull_target = st.sidebar.text_input("Model to Pull", value="nomic-embed-text")
    if st.sidebar.button("Pull Model"):
        with st.spinner(f"Pulling model '{pull_target}'... (Check terminal for live bytes progress)"):
            success = pull_model_if_missing(client, pull_target)
            if success:
                st.sidebar.success(f"Model '{pull_target}' pulled successfully!")
                st.rerun()
            else:
                st.sidebar.error(f"Failed to pull '{pull_target}'.")

# Initialize Directories
for d in ["./data/past_proposals", "./input", "./output", "./local_vector_db"]:
    os.makedirs(d, exist_ok=True)

# ==============================================================================
# MAIN PAGE LAYOUT
# ==============================================================================
st.markdown("<h1 style='margin-bottom:0;'>⚡ Local RFP Response Automation</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:1.1rem; margin-top:5px;'>Generate production-grade RFP responses entirely offline using Ollama & ChromaDB</p>", unsafe_allow_html=True)

# Create layout tabs
tab_dash, tab_ingest, tab_extract, tab_review = st.tabs([
    "📊 System Dashboard", 
    "📁 Knowledge Ingestion", 
    "🔍 RFP Parser", 
    "✍️ Response Builder & Export"
])

# ------------------------------------------------------------------------------
# TAB 1: SYSTEM DASHBOARD
# ------------------------------------------------------------------------------
with tab_dash:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("RAG Pipeline Configuration Statistics")
    
    # Try fetching database stats
    db_ok = False
    kb_stats = {"chunks": 0, "files": 0}
    if ollama_online:
        try:
            kb = load_kb_resource("./local_vector_db", selected_embed_model)
            db = kb.get_vector_store()
            db_data = db.get()
            kb_stats["chunks"] = len(db_data.get("ids", []))
            
            # Count unique source files
            metadatas = db_data.get("metadatas", [])
            sources = set()
            if metadatas:
                for m in metadatas:
                    if m and "source_file" in m:
                        sources.add(m["source_file"])
            kb_stats["files"] = len(sources)
            db_ok = True
        except Exception as e:
            st.error(f"Failed to read local vector database: {e}")

    # Stat metric columns
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Ingested Documents", value=kb_stats["files"] if db_ok else "N/A", help="Total unique past proposal files loaded into the vector database.")
    with col2:
        st.metric("Vector DB Chunks", value=kb_stats["chunks"] if db_ok else "N/A", help="Total text segments mapped to embeddings.")
    with col3:
        st.metric("Connection Health", value="Online 🟢" if ollama_online else "Offline 🔴")
        
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("System Architecture")
    st.markdown("""
    This application orchestrates a fully local **Retrieval-Augmented Generation (RAG)** pipeline:
    1. **Knowledge Base Ingestion**: Past proposals (PDFs, DOCX, TXT, Excel) are loaded, parsed, split into 500-token chunks, embedded using `nomic-embed-text`, and cached locally in a persistent ChromaDB instance.
    2. **RFP Question Extraction**: An uploaded RFP PDF/DOCX is parsed chunk-by-chunk by `gemma4:e4b` to extract structured JSON questions.
    3. **Similarity Search**: Each question executes a nearest-neighbor lookup across past proposals (Top-K=4 context blocks).
    4. **Response Generation**: The local LLM drafts final answers strictly bound to retrieved context blocks. No hallucinations allowed!
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 2: KNOWLEDGE INGESTION
# ------------------------------------------------------------------------------
with tab_ingest:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Index Past Proposals")
    st.write("Upload documents (PDF, DOCX, TXT, Excel) to incorporate them into the offline RAG vector index:")
    
    uploaded_files = st.file_uploader(
        "Upload Past Proposal Files", 
        type=["pdf", "docx", "txt", "xlsx", "xls"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("Start Vector Index Ingestion"):
            if not ollama_online:
                st.error("Ollama is offline. Start the service to compute embeddings.")
            else:
                progress_container = st.container()
                log_placeholder = st.empty()
                
                # Setup loading resource
                kb = load_kb_resource("./local_vector_db", selected_embed_model)
                
                ingest_count = 0
                for index, f_uploaded in enumerate(uploaded_files):
                    f_name = f_uploaded.name
                    f_path = os.path.join("./data/past_proposals", f_name)
                    
                    # Write to proposals directory
                    with open(f_path, "wb") as f_out:
                        f_out.write(f_uploaded.getbuffer())
                    
                    log_placeholder.info(f"Ingesting file {index + 1}/{len(uploaded_files)}: {f_name}...")
                    
                    # Load, chunk, and embed
                    chunks_added = kb.ingest_folder("./data/past_proposals")
                    ingest_count += chunks_added
                
                log_placeholder.success(f"Successfully processed proposal documents. Generated and saved vector segments!")
                st.balloons()
                time.sleep(2)
                st.rerun()

    # List of currently available files in past_proposals folder
    st.subheader("Currently Indexed Proposals")
    local_proposals = [
        f for f in os.listdir("./data/past_proposals") 
        if os.path.isfile(os.path.join("./data/past_proposals", f)) and not f.startswith('.')
    ]
    if local_proposals:
        df_files = pd.DataFrame({
            "File Name": local_proposals,
            "Path": [f"./data/past_proposals/{f}" for f in local_proposals],
            "Type": [os.path.splitext(f)[1].upper() for f in local_proposals]
        })
        st.dataframe(df_files, use_container_width=True)
    else:
        st.info("No documents are currently indexed in `./data/past_proposals`.")
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 3: RFP QUESTION EXTRACTOR
# ------------------------------------------------------------------------------
with tab_extract:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Parse Target RFP Document")
    st.write("Upload a target RFP document to extract requirements, questions, and action items:")
    
    rfp_file = st.file_uploader("Upload Target RFP File", type=["pdf", "docx", "txt"])
    
    if rfp_file:
        # Save file to input directory
        rfp_path = os.path.join("./input", rfp_file.name)
        with open(rfp_path, "wb") as f:
            f.write(rfp_file.getbuffer())
            
        st.success(f"Uploaded RFP target saved to: `{rfp_path}`")
        
        if st.button("Extract RFP Questions"):
            if not ollama_online:
                st.error("Ollama is offline. Start the service to extract questions.")
            else:
                with st.spinner("Analyzing document structure and extracting questions... (using local LLM)"):
                    try:
                        questions_extracted = extract_rfp_questions(rfp_path, model_name=selected_gen_model)
                        st.session_state.extracted_questions = questions_extracted
                        st.session_state.selected_rfp_filename = rfp_file.name
                        st.success(f"Parsed document. Successfully extracted {len(questions_extracted)} questions!")
                    except Exception as e:
                        st.error(f"Error during question extraction: {e}")
                        
    # Display extracted questions
    if st.session_state.extracted_questions:
        st.subheader(f"Extracted Questions from: {st.session_state.selected_rfp_filename}")
        df_q = pd.DataFrame(st.session_state.extracted_questions)
        st.dataframe(df_q, use_container_width=True)
        st.info("Head to the 'Response Builder & Export' tab to draft answers for these items.")
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 4: RESPONSE BUILDER & EXPORT
# ------------------------------------------------------------------------------
with tab_review:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Draft RFP Responses (RAG)")
    
    if not st.session_state.extracted_questions:
        st.info("No RFP questions extracted yet. Please upload and parse an RFP in the 'RFP Parser' tab.")
    else:
        # Check database is present
        db_ready = False
        try:
            kb = load_kb_resource("./local_vector_db", selected_embed_model)
            db_data = kb.get_vector_store().get()
            if db_data.get("ids", []):
                db_ready = True
        except Exception:
            pass

        if not db_ready:
            st.warning("⚠️ Warning: The knowledge base vector database is empty. Generated responses will state 'Information not found in knowledge base'.")

        col_act1, col_act2 = st.columns([1, 4])
        with col_act1:
            trigger_generation = st.button("Batch Generate All Drafts")
            
        if trigger_generation:
            kb = load_kb_resource("./local_vector_db", selected_embed_model)
            engine = RFPResponseEngine(knowledge_base=kb, model_name=selected_gen_model)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, q_obj in enumerate(st.session_state.extracted_questions):
                q_id = q_obj.get("id", str(idx + 1))
                q_text = q_obj.get("question", "")
                
                status_text.text(f"Generating draft response for Question {q_id}...")
                
                # Generate RAG response
                response_draft = engine.generate_response(q_text)
                
                # Keep metadata
                response_draft["id"] = q_id
                response_draft["type"] = q_obj.get("type", "general")
                
                # Store in session state
                st.session_state.draft_responses[q_id] = response_draft
                
                # Update progress
                progress_bar.progress((idx + 1) / len(st.session_state.extracted_questions))
                
            status_text.success("Draft responses generation complete!")
            st.balloons()

        # Display drafted answers for editing
        if st.session_state.draft_responses:
            st.divider()
            st.subheader("Review and Edit Responses")
            
            # Summary metrics
            total_q = len(st.session_state.extracted_questions)
            low_confidence_items = [r for r in st.session_state.draft_responses.values() if r["low_confidence"]]
            
            sc1, sc2 = st.columns(2)
            with sc1:
                st.metric("Total Drafted", value=len(st.session_state.draft_responses))
            with sc2:
                st.metric("Review Required (Low Confidence) ⚠️", value=len(low_confidence_items))
                
            st.divider()
            
            # Interactive form to edit responses
            for idx, q_obj in enumerate(st.session_state.extracted_questions):
                q_id = q_obj.get("id", str(idx + 1))
                draft = st.session_state.draft_responses.get(q_id)
                
                if not draft:
                    continue
                
                # Border box highlighting if review is required
                status_emoji = "⚠️ Review Required" if draft["low_confidence"] else "✅ Draft Ready"
                card_title = f"Question {q_id} ({q_obj.get('type', 'general')}) — {status_emoji}"
                
                with st.expander(card_title, expanded=draft["low_confidence"]):
                    st.markdown(f"**Question:**\n> {draft['question']}")
                    
                    # Editable draft response
                    edited_answer = st.text_area(
                        "Draft Response:",
                        value=draft["answer"],
                        key=f"edit_{q_id}",
                        height=200
                    )
                    
                    # Update local state if edited
                    if edited_answer != draft["answer"]:
                        st.session_state.draft_responses[q_id]["answer"] = edited_answer
                        # Check confidence case insensitively if edited
                        st.session_state.draft_responses[q_id]["low_confidence"] = "information not found" in edited_answer.lower()
                    
                    # Citations info
                    citations_str = ", ".join([f"`{c}`" for c in draft["citations"]]) if draft["citations"] else "None"
                    st.markdown(f"**Citations:** {citations_str}")

            # Compile and Export Options
            st.divider()
            st.subheader("Compile & Export Draft")
            
            if st.button("Export draft_response.md"):
                # Compile markdown string
                md_content = "# Draft RFP Response\n\n"
                md_content += f"- **Generated on**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                md_content += f"- **Source RFP**: {st.session_state.selected_rfp_filename}\n"
                md_content += f"- **Model**: `{selected_gen_model}`\n"
                md_content += f"- **Embeddings**: `{selected_embed_model}`\n\n"
                
                md_content += "## Status Summary\n\n"
                md_content += f"- **Total Questions**: {total_q}\n"
                md_content += f"- **Drafts Ready**: {total_q - len(low_confidence_items)}\n"
                md_content += f"- **Low Confidence (Human Review Required)**: {len(low_confidence_items)} ⚠️\n\n"
                md_content += "---\n\n"
                
                md_content += "## Responses\n\n"
                for q_obj in st.session_state.extracted_questions:
                    q_id = q_obj.get("id")
                    d_obj = st.session_state.draft_responses.get(q_id)
                    if d_obj:
                        status_str = "⚠️ REQUIRES REVIEW" if d_obj['low_confidence'] else "✅ COMPLETED"
                        md_content += f"### Question {d_obj['id']} ({d_obj['type']})\n"
                        md_content += f"- **Status**: {status_str}\n"
                        
                        citations_str = ", ".join([f"`{c}`" for c in d_obj['citations']]) if d_obj['citations'] else "None"
                        md_content += f"- **Citations**: {citations_str}\n\n"
                        
                        md_content += "**Question:**\n"
                        md_content += f"> {d_obj['question']}\n\n"
                        
                        md_content += "**Draft Response:**\n"
                        md_content += f"{d_obj['answer']}\n\n"
                        md_content += "---\n\n"

                # Write to disk
                output_path = "./output/draft_response.md"
                with open(output_path, "w", encoding="utf-8") as f_out:
                    f_out.write(md_content)
                    
                st.success(f"Draft successfully saved to `{output_path}`.")
                
                # Provide instant download button in Streamlit
                st.download_button(
                    label="Download Markdown File",
                    data=md_content,
                    file_name="draft_response.md",
                    mime="text/markdown"
                )
    st.markdown("</div>", unsafe_allow_html=True)
