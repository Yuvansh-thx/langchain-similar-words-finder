import csv
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

load_dotenv()

DEFAULT_OLLAMA_EMBED_MODELS = ["nomic-embed-text", "llama3.2:1b", "qwen2.5:1.5b"]


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


def load_words_from_csv(file_path: str) -> list[Document]:
    """Load words from a CSV file into LangChain Document objects."""
    docs: list[Document] = []
    with open(file_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            word = (row.get("Words") or next(iter(row.values()), "")).strip()
            if word:
                docs.append(Document(page_content=word, metadata={"row": idx}))
    return docs


@st.cache_resource(show_spinner=False)
def build_vector_store(
    provider: str,
    model_name: str,
    base_url: str,
    api_key: str,
    csv_path: str,
) -> FAISS:
    """Create and cache a FAISS vector store from CSV words."""
    docs = load_words_from_csv(csv_path)
    if provider == "FastEmbed (Local & Streamlit Cloud)":
        embeddings = FastEmbedEmbeddings(model_name=model_name)
    elif provider == "Ollama (Local / Remote)":
        embeddings = OllamaEmbeddings(model=model_name, base_url=base_url)
    else:
        embeddings = OpenAIEmbeddings(
            model=model_name,
            api_key=api_key,
            base_url=base_url or None,
        )
    return FAISS.from_documents(docs, embeddings)


st.set_page_config(page_title="Similar Words Finder", page_icon=":robot:")
st.header("Find Similar Things (Embeddings + FAISS)")
st.caption("Semantic similarity search over words using embeddings and FAISS vector search.")

provider_options = [
    "FastEmbed (Local & Streamlit Cloud)",
    "Ollama (Local / Remote)",
    "Cloud API (OpenAI-Compatible)",
]
default_provider = get_setting("EMBED_PROVIDER", provider_options[0])
provider_index = (
    provider_options.index(default_provider)
    if default_provider in provider_options
    else 0
)

with st.sidebar:
    st.subheader("Embedding Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)

    api_key = ""
    base_url = ""
    if provider == "FastEmbed (Local & Streamlit Cloud)":
        model_name = st.text_input(
            "FastEmbed Model",
            value=get_setting("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"),
            help="Runs locally on CPU with no API key or separate server needed.",
        )
    elif provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        idx = (
            DEFAULT_OLLAMA_EMBED_MODELS.index(default_model)
            if default_model in DEFAULT_OLLAMA_EMBED_MODELS
            else 0
        )
        selected_model = st.selectbox(
            "Ollama Embedding Model", DEFAULT_OLLAMA_EMBED_MODELS, index=idx
        )
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input(
            "Ollama Base URL",
            value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    else:
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        model_name = st.text_input(
            "Embedding Model",
            value=get_setting("EMBED_MODEL", "text-embedding-3-small"),
        )
        api_key = st.text_input(
            "API Key",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
        )

    top_k = st.slider("Number of matches", min_value=1, max_value=5, value=2)

with st.form("similarity_form"):
    user_input = st.text_input("You:", placeholder="Try: Mango, Puppy, Football...")
    submit = st.form_submit_button("Find Similar Things")

if submit:
    if not user_input.strip():
        st.warning("Please enter a word or phrase first.")
    elif provider == "Cloud API (OpenAI-Compatible)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or Secrets.")
    else:
        try:
            with st.spinner("Embedding and searching FAISS index..."):
                db = build_vector_store(
                    provider=provider,
                    model_name=model_name.strip(),
                    base_url=base_url.strip(),
                    api_key=api_key.strip(),
                    csv_path="myData.csv",
                )
                docs = db.similarity_search(user_input.strip(), k=top_k)

            st.subheader("Top Matches:")
            for rank, doc in enumerate(docs, start=1):
                st.write(f"{rank}. **{doc.page_content}**")
        except Exception as exc:
            st.error(f"Similarity search failed: {exc}")
