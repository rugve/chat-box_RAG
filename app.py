"""The Streamlit interface. Start it with:  python -m streamlit run app.py

This file is only the screen. Reading PDFs is in pdf_processor.py, search is in
vector_store.py and the AI part is in llm_service.py.
"""

import streamlit as st

import config
import llm_service
import pdf_processor
import vector_store

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="centered")

# small css tweaks so it fits better on a phone
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 6rem; max-width: 820px;}
      .stButton > button {border-radius: 10px;}
      @media (max-width: 640px) {.block-container {padding-left: 0.8rem; padding-right: 0.8rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLE_QUESTIONS = [
    "Give me a short summary of the document(s).",
    "What are the key points I should know?",
    "Which topics or sections does the document cover?",
]


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads ~90 MB)...")
def get_embedder(backend):
    return vector_store.load_embedder(backend)


def init_state():
    if "store" not in st.session_state:
        st.session_state.store = None  # made later, loading the model takes a while
    defaults = {
        "messages": [],        # each one: role, content, found, sources, cited
        "docs": {},            # name -> pages, chunks, warnings, file_id
        "failed": {},          # file_id -> error text
        "ignored": set(),      # files the user removed (the upload box still holds them)
        "uploader_key": 0,     # bumping this empties the upload box
        "pending_question": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_store():
    if st.session_state.store is None:
        backend = config.get_settings().embedding_backend
        st.session_state.store = vector_store.VectorStore(get_embedder(backend))
    return st.session_state.store


def reset_session():
    if st.session_state.store is not None:
        st.session_state.store.clear()
    st.session_state.update(messages=[], docs={}, failed={}, ignored=set(), pending_question=None)
    st.session_state.uploader_key += 1


def remove_document(name):
    info = st.session_state.docs.pop(name, None)
    if info:
        st.session_state.ignored.add(info["file_id"])
        get_store().remove_document(name)


def unique_name(name, file_id):
    # two different files with the same name become "name (2)", "name (3)", ...
    candidate = name
    n = 2
    while candidate in st.session_state.docs and st.session_state.docs[candidate]["file_id"] != file_id:
        candidate = f"{name} ({n})"
        n += 1
    return candidate


def process_upload(uploaded_file, file_id):
    settings = config.get_settings()
    name = unique_name(uploaded_file.name, file_id)

    with st.status(f"Processing {name}...", expanded=True) as status:
        try:
            st.write("📖 Reading the text...")
            doc = pdf_processor.process_pdf(name, uploaded_file.getvalue(), use_ocr=settings.enable_ocr)
            st.write(f"🧠 Embedding {len(doc.chunks)} chunks...")
            bar = st.progress(0.0)
            get_store().add_document(doc, progress=bar.progress)
        except pdf_processor.PDFProcessingError as e:
            status.update(label=f"Couldn't process {name}", state="error")
            st.session_state.failed[file_id] = str(e)
            return
        except Exception as e:
            # don't crash the whole page, show what happened instead
            status.update(label=f"Something went wrong with {name}", state="error")
            st.session_state.failed[file_id] = (
                f"Unexpected error: {e}. If it's about the embedding model, check the README "
                "troubleshooting section (EMBEDDING_BACKEND=hashing is an offline fallback)."
            )
            return
        status.update(label=f"{name} is ready", state="complete", expanded=False)

    st.session_state.docs[name] = {
        "file_id": file_id,
        "pages": doc.page_count,
        "chunks": len(doc.chunks),
        "warnings": doc.warnings,
    }


def sync_uploads(files):
    # make the index match whatever is in the upload box right now
    current = {(f.name, f.size): f for f in (files or [])}

    # file was removed with the little x
    for name, info in list(st.session_state.docs.items()):
        if info["file_id"] not in current:
            st.session_state.docs.pop(name)
            get_store().remove_document(name)
    st.session_state.ignored &= set(current)
    st.session_state.failed = {k: v for k, v in st.session_state.failed.items() if k in current}

    done = {info["file_id"] for info in st.session_state.docs.values()}
    for file_id, uploaded in current.items():
        if file_id in done or file_id in st.session_state.ignored or file_id in st.session_state.failed:
            continue
        process_upload(uploaded, file_id)


def show_sources(sources, cited):
    if not sources:
        return
    label = "📌 Sources" if cited else "📌 Passages searched (the AI didn't cite specific ones)"
    with st.expander(label):
        for s in sources:
            st.markdown(f"**[S{s['label']}] {s['doc_name']} — page {s['page']}** · match {s['score']:.2f}")
            st.text(s["text"])


def render_history():
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("found"):
                show_sources(msg.get("sources"), msg.get("cited", False))


def answer_question(question):
    settings = config.get_settings()
    store = get_store()

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents and thinking..."):
            try:
                # a very short follow-up like "why?" gets searched together with the last question
                earlier = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
                query = f"{earlier[-1]} {question}" if earlier and len(question.split()) < 5 else question

                hits = store.search(query, k=config.TOP_K, min_score=settings.min_relevance)
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
                answer = llm_service.generate_answer(question, hits, history, settings)
            except llm_service.LLMError as e:
                st.error(str(e))
                return
            except Exception as e:
                st.error(f"Unexpected error: {e}")
                return

        st.markdown(answer.text)
        sources = [vars(s) for s in answer.sources]
        if answer.found:
            show_sources(sources, answer.cited)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({
        "role": "assistant", "content": answer.text, "found": answer.found,
        "sources": sources, "cited": answer.cited,
    })


# ---- page layout ----
init_state()
settings = config.get_settings()

with st.sidebar:
    st.header("📄 Documents")
    files = st.file_uploader(
        "Drag & drop PDFs here",
        type="pdf",
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        help=f"Up to {config.MAX_FILE_MB} MB and {config.MAX_PAGES} pages per file.",
    )
    sync_uploads(files)

    for name, info in list(st.session_state.docs.items()):
        left, right = st.columns([5, 1])
        left.markdown(f"**{name}**  \n{info['pages']} pages · {info['chunks']} chunks")
        if right.button("✕", key=f"rm_{name}", help=f"Remove {name}"):
            remove_document(name)
            st.rerun()
        for warning in info["warnings"]:
            st.warning(warning, icon="⚠️")
    for message in st.session_state.failed.values():
        st.error(message)

    if st.session_state.store is not None and st.session_state.docs:
        stats = st.session_state.store.stats()
        st.caption(f"Indexed: {stats['documents']} document(s) · {stats['pages']} pages · {stats['chunks']} chunks")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.button("🔄 New session (remove all)", use_container_width=True):
        reset_session()
        st.rerun()
    st.caption(
        f"AI: {settings.provider} · {settings.active_model}\n\n"
        "Searching runs on your computer. Only the few passages relevant to each question "
        "are sent to the AI service."
    )

st.title("📄 Chat with your PDFs")
has_docs = bool(st.session_state.docs)

if not has_docs:
    st.info("👈 Upload one or more PDFs in the sidebar to get started.")
elif not st.session_state.messages:
    st.markdown("**Ready!** Ask anything about your documents, or try an example:")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, key=f"ex_{example}"):
            st.session_state.pending_question = example
            st.rerun()

render_history()

typed = st.chat_input("Ask a question about your documents...", disabled=not has_docs)
question = typed or st.session_state.pop("pending_question", None)
st.session_state.pending_question = None
if question and has_docs:
    answer_question(question)
