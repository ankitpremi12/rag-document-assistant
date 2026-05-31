import os
import sys
import json
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DB_STORAGE_PATH = "vectordb"
ACTIVE_LLM = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🧠",
    layout="wide"
)

st.title("ANKIT's Document Assistant")

def fetch_db_config():
    cfg_file = os.path.join(DB_STORAGE_PATH, "db_settings.json")
    if os.path.exists(cfg_file):
        with open(cfg_file) as f:
            return json.load(f)
    return {}

with st.sidebar:
    st.divider()
    max_results = st.slider("Retrieval Limit (Top-K)", min_value=1, max_value=8, value=4)
    st.divider()

    if st.button("Reset Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.markdown("**Try asking:**")
    example_prompts = [
        "What are the terms of service?",
        "What data is collected about users?",
        "How can I cancel my subscription?",
        "What happens in case of a dispute?",
        "What are the refund policies?",
    ]
    for prompt_text in example_prompts:
        if st.button(prompt_text, use_container_width=True, key=prompt_text):
            st.session_state.queued_prompt = prompt_text
            st.rerun()

@st.cache_resource(show_spinner="Warming up engine and loading database...")
def initialize_system():
    from src.embedder import restore_vector_index
    from src.retriever import SemanticSearcher
    from src.generator import ResponseSynthesizer

    faiss_idx, text_segments, meta_info, db_cfg = restore_vector_index(DB_STORAGE_PATH)
    transformer_id = db_cfg.get("transformer_name", "all-MiniLM-L6-v2")
    
    search_engine = SemanticSearcher(faiss_idx, text_segments, transformer_model=transformer_id)
    responder = ResponseSynthesizer(llm_id=ACTIVE_LLM)
    responder.initialize_model()
    
    return search_engine, responder, len(text_segments)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

for chat_msg in st.session_state.chat_history:
    with st.chat_message(chat_msg["actor"], avatar="👤" if chat_msg["actor"] == "user" else "💬"):
        st.markdown(chat_msg["text"])
        if chat_msg.get("references"):
            with st.expander("📖 View Retrieved Context", expanded=False):
                for idx, ref in enumerate(chat_msg["references"]):
                    st.markdown(f"**[Match {idx+1}]** *(Confidence: {ref['relevance']:.3f})*")
                    st.markdown(f"> {ref['content'][:300]}...")
                    if idx < len(chat_msg["references"]) - 1:
                        st.divider()

mandatory_components = ["faiss_index.bin", "text_store.json", "db_settings.json"]
missing_components = [comp for comp in mandatory_components if not os.path.exists(os.path.join(DB_STORAGE_PATH, comp))]

if not os.path.exists(DB_STORAGE_PATH) or missing_components:
    st.error(
        "Database is missing or corrupt. Run `python setup.py` first to process documents. "
        f"Missing items: {', '.join(missing_components) if missing_components else 'vectordb folder'}"
    )
    st.stop()

user_query = st.session_state.queued_prompt
st.session_state.queued_prompt = None

if user_query is None:
    user_query = st.chat_input("Type your question here...")

if user_query:
    st.session_state.chat_history.append({"actor": "user", "text": user_query})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="💬"):
        try:
            searcher, generator, total_chunks = initialize_system()

            found_segments = searcher.search(user_query, limit=max_results)

            response_box = st.empty()
            accumulated_text = ""

            for next_token in generator.stream_response(user_query, found_segments):
                accumulated_text += next_token
                response_box.markdown(accumulated_text + "▌")

            response_box.markdown(accumulated_text)

            with st.expander("📖 View Retrieved Context", expanded=False):
                for idx, ref in enumerate(found_segments):
                    st.markdown(f"**[Match {idx+1}]** *(Confidence: {ref['relevance']:.3f})*")
                    st.markdown(f"> {ref['content'][:300]}...")
                    if idx < len(found_segments) - 1:
                        st.divider()

            st.session_state.chat_history.append({
                "actor": "assistant",
                "text": accumulated_text,
                "references": found_segments
            })

        except Exception as err:
            err_msg = f"System Error: {str(err)}"
            st.error(err_msg)
            st.session_state.chat_history.append({
                "actor": "assistant",
                "text": err_msg,
                "references": []
            })
