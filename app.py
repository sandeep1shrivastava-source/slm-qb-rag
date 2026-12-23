import io
import re
import time
import sqlite3
import zipfile
import requests
from openai import OpenAI
import anthropic
from datetime import datetime
import numpy as np
import pymupdf
from docx import Document
import streamlit as st
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload
from google import genai

st.set_page_config(page_title="SLM QB Generator (Cloud RAG + BTL)", layout="wide")

# --- 1. Google OAuth Login Gate ---
if not st.user.is_logged_in:
    st.title("SLM QB Generator (RAG + BTL)")
    st.info("Please sign in with your Google account to access the Question Bank Generator.")
    if st.button("Sign in with Google", type="primary"):
        st.login()
    st.stop()

# Initialize session-level Gemini token tracking
if "token_usage" not in st.session_state:
    st.session_state["token_usage"] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
    }

# --- 2. Config & Helpers ---
DB_PATH = "rag_store.db"
EMBED_MODEL = "text-embedding-001"
GEN_MODEL = "gemini-2.5-flash"

BTL_LEVELS = {
    "L1 - Remember": "recall facts, terms, basic concepts, and definitions (verbs: define, list, identify, recall).",
    "L2 - Understand": "explain ideas, interpret, summarize, classify (verbs: explain, summarize, compare, interpret).",
    "L3 - Apply": "use information in new situations, solve problems, calculate (verbs: apply, solve, demonstrate, calculate).",
    "L4 - Analyze": "draw connections, differentiate, diagnose causes, break down components (verbs: analyze, differentiate, examine, diagnose).",
    "L5 - Evaluate": "justify a stand or decision, critique, judge validity (verbs: evaluate, critique, justify, defend).",
    "L6 - Create": "design, formulate, propose a new solution or model (verbs: design, formulate, construct, propose).",
}

gemini_client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def extract_drive_folder_id(raw_input: str) -> str:
    """Accept either a raw Google Drive folder ID or a full Drive folder URL."""
    raw = raw_input.strip()
    if not raw:
        return ""
    match = re.search(r"/folders/([a-zA-Z0-9_-]+)", raw)
    if match:
        return match.group(1)
    match = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", raw)
    if match:
        return match.group(1)
    return raw


def get_drive_service():
    creds = service_account.Credentials.from_service_account_info(
        dict(st.secrets["gcp_service_account"]),
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    return build("drive", "v3", credentials=creds)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS files (
            file_id TEXT PRIMARY KEY,
            name TEXT,
            modified_time TEXT,
            doc_type TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id TEXT,
            doc_type TEXT,
            subject TEXT,
            source TEXT DEFAULT 'original',
            text TEXT,
            embedding BLOB
        )
    """)
    try:
        conn.execute("ALTER TABLE chunks ADD COLUMN source TEXT DEFAULT 'original'")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    return conn


def get_embedding(text: str, api_key: str = None) -> np.ndarray:
    key = (api_key or st.secrets.get("GEMINI_API_KEY", "")).strip()
    client = genai.Client(api_key=key)
    for attempt in range(3):
        try:
            res = client.models.embed_content(model=EMBED_MODEL, contents=text)
            vec = np.array(res.embeddings[0].values, dtype=np.float32)
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 0 else vec
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise e


def generate_with_ai(provider: str, model_name: str, prompt: str, api_key: str) -> str:
    if provider == "Gemini":
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(model=model_name, contents=prompt)

        # Track real-time token consumption
        if hasattr(resp, "usage_metadata") and resp.usage_metadata:
            um = resp.usage_metadata
            u = st.session_state["token_usage"]
            u["input_tokens"] += getattr(um, "prompt_token_count", 0) or 0
            u["output_tokens"] += getattr(um, "candidates_token_count", 0) or 0
            u["thinking_tokens"] += getattr(um, "thoughts_token_count", 0) or 0
            u["total_tokens"] += getattr(um, "total_token_count", 0) or 0
            u["calls"] += 1

        return resp.text or ""
    elif provider == "ChatGPT (OpenAI)":
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are an expert academic assessment designer creating Question Banks (QBs)."},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""
    elif provider == "Claude (Anthropic)":
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model_name,
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text if resp.content else ""
    return ""


def chunk_text(text: str, chunk_words=350, overlap=50):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_words]))
        start += chunk_words - overlap
    return chunks


def extract_text_from_bytes(data: bytes, name: str, mime: str) -> str:
    if name.lower().endswith(".pdf") or mime == "application/pdf":
        doc = pymupdf.open(stream=data, filetype="pdf")
        return "\n".join(p.get_text("text") for p in doc)
    elif name.lower().endswith(".docx") or "wordprocessingml" in mime:
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif name.lower().endswith((".txt", ".md", ".csv")) or mime.startswith("text/"):
        return data.decode("utf-8", errors="ignore")
    return ""


def index_zip_bytes(zip_bytes: bytes, zip_name: str, doc_type: str = "slm") -> tuple[int, int]:
    """Extract supported chapter files from a ZIP and index them into rag_store.db."""
    conn = init_db()
    cur = conn.cursor()
    indexed, skipped = 0, 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            inner_name = info.filename.split("/")[-1]
            if not inner_name.lower().endswith((".pdf", ".docx", ".txt", ".md", ".csv")):
                skipped += 1
                continue
            file_bytes = zf.read(info.filename)
            text = extract_text_from_bytes(file_bytes, inner_name, "")
            chunks = chunk_text(text)
            if not chunks:
                skipped += 1
                continue
            fid = f"zip::{zip_name}::{info.filename}"
            cur.execute("DELETE FROM chunks WHERE file_id = ?", (fid,))
            subject = inner_name.rsplit(".", 1)[0]
            for ch in chunks:
                vec = get_embedding(ch)
                cur.execute(
                    "INSERT INTO chunks (file_id, doc_type, subject, source, text, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                    (fid, doc_type, subject, "original", ch, vec.tobytes()),
                )
            cur.execute(
                "INSERT OR REPLACE INTO files (file_id, name, modified_time, doc_type) VALUES (?, ?, ?, ?)",
                (fid, inner_name, datetime.now().isoformat(), doc_type),
            )
            conn.commit()
            indexed += 1
    conn.close()
    return indexed, skipped


def sync_drive_folder(root_folder_id: str):
    service = get_drive_service()
    conn = init_db()
    cur = conn.cursor()

    def walk(folder_id: str, doc_type: str = "general"):
        results = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            fields="files(id, name, mimeType, modifiedTime)",
            pageSize=100,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()

        files_found = results.get("files", [])
        st.write(f"Debug: Folder `{folder_id}` returned **{len(files_found)}** item(s).")
        for f in files_found:
            st.write(f"- `{f['name']}` ({f['mimeType']})")

        indexed, skipped = 0, 0
        for f in files_found:
            fid, name, mime, mod_time = f["id"], f["name"], f["mimeType"], f.get("modifiedTime", "")
            if mime == "application/vnd.google-apps.folder":
                sub_i, sub_s = walk(fid, name.lower())
                indexed += sub_i
                skipped += sub_s
                continue

            row = cur.execute("SELECT modified_time FROM files WHERE file_id = ?", (fid,)).fetchone()
            if row and row[0] == mod_time:
                skipped += 1
                continue

            buf = io.BytesIO()
            try:
                if mime == "application/vnd.google-apps.document":
                    req = service.files().export_media(fileId=fid, mimeType="text/plain")
                    mime = "text/plain"
                elif mime == "application/vnd.google-apps.spreadsheet":
                    req = service.files().export_media(fileId=fid, mimeType="text/csv")
                    mime = "text/csv"
                elif mime == "application/vnd.google-apps.presentation":
                    req = service.files().export_media(fileId=fid, mimeType="text/plain")
                    mime = "text/plain"
                elif mime.startswith("application/vnd.google-apps."):
                    st.write(f"Skipping unsupported Google file: `{name}` ({mime})")
                    skipped += 1
                    continue
                else:
                    req = service.files().get_media(fileId=fid, supportsAllDrives=True)

                downloader = MediaIoBaseDownload(buf, req)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            except Exception as e:
                st.warning(f"Could not download `{name}` ({mime}): {e}")
                skipped += 1
                continue

            text = extract_text_from_bytes(buf.getvalue(), name, mime)
            chunks = chunk_text(text)
            if not chunks:
                continue

            cur.execute("DELETE FROM chunks WHERE file_id = ?", (fid,))
            for ch in chunks:
                vec = get_embedding(ch)
                cur.execute(
                    "INSERT INTO chunks (file_id, doc_type, subject, source, text, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                    (fid, doc_type, name.rsplit(".", 1)[0], "original", ch, vec.tobytes()),
                )
            cur.execute(
                "INSERT OR REPLACE INTO files (file_id, name, modified_time, doc_type) VALUES (?, ?, ?, ?)",
                (fid, name, mod_time, doc_type),
            )
            conn.commit()
            indexed += 1
        return indexed, skipped

    counts = walk(root_folder_id)
    conn.close()
    return counts


def retrieve_context(query: str, doc_type: str = None, top_k: int = 8):
    conn = init_db()
    sql = "SELECT doc_type, subject, source, text, embedding FROM chunks"
    params = []
    if doc_type:
        sql += " WHERE doc_type = ?"
        params.append(doc_type.lower())
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    if not rows:
        return []

    q_vec = get_embedding(query)
    scored = []
    for d_type, subj, src, text, blob in rows:
        emb = np.frombuffer(blob, dtype=np.float32)
        score = float(np.dot(q_vec, emb))
        if src == "approved":
            score += 0.05
        scored.append((score, {"doc_type": d_type, "subject": subj, "source": src, "text": text}))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def upload_qb_docx_to_drive(dest_folder_id: str, filename: str, content_text: str):
    service = get_drive_service()
    doc = Document()
    doc.add_heading(filename.replace(".docx", ""), level=1)
    for line in content_text.splitlines():
        if line.strip():
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    media = MediaIoBaseUpload(
        buf,
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        resumable=False,
    )
    file_meta = {"name": filename, "parents": [dest_folder_id]}
    return service.files().create(
        body=file_meta,
        media_body=media,
        fields="id, name",
        supportsAllDrives=True,
    ).execute()


def build_docx_bytes(title: str, content_text: str) -> bytes:
    doc = Document()
    doc.add_heading(title, level=1)
    for line in content_text.splitlines():
        if line.strip():
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def index_approved_text(file_id: str, doc_type: str, subject: str, text: str):
    conn = init_db()
    cur = conn.cursor()
    for ch in chunk_text(text):
        vec = get_embedding(ch)
        cur.execute(
            "INSERT INTO chunks (file_id, doc_type, subject, source, text, embedding) VALUES (?, ?, ?, ?, ?, ?)",
            (file_id, doc_type, subject, "approved", ch, vec.tobytes()),
        )
    conn.commit()
    conn.close()


def extract_stems(markdown_text: str) -> list[str]:
    """Pull brief question lines from generated text to prevent duplicates in later batches."""
    stems = []
    for line in markdown_text.splitlines():
        clean = line.strip()
        if re.match(r"^(?:\*\*)?(?:Q(?:uestion)?\s*\d+|\d+[\.\)])", clean, re.IGNORECASE):
            stems.append(clean[:140])
    return stems


# --- 3. Sidebar (Account, Provider, Retrieval & Token Usage) ---
with st.sidebar:
    st.write(f"Signed in as **{st.user.name}**")
    if st.button("Log out"):
        st.logout()
    st.divider()

    st.subheader("AI Provider & Keys")
    ai_provider = st.selectbox(
        "Generation Model Provider",
        ["Gemini", "ChatGPT (OpenAI)", "Claude (Anthropic)"],
    )

    if ai_provider == "Gemini":
        active_api_key = st.text_input(
            "Gemini API Key",
            value=st.secrets.get("GEMINI_API_KEY", ""),
            type="password",
        )
        active_model = st.text_input("Gemini Model", value=GEN_MODEL)
    elif ai_provider == "ChatGPT (OpenAI)":
        active_api_key = st.text_input(
            "OpenAI API Key",
            value=st.secrets.get("OPENAI_API_KEY", ""),
            type="password",
        )
        active_model = st.text_input("OpenAI Model", value="gpt-6.2-sol")
    else:
        active_api_key = st.text_input(
            "Anthropic API Key",
            value=st.secrets.get("ANTHROPIC_API_KEY", ""),
            type="password",
        )
        active_model = st.text_input("Claude Model", value="claude-opus-5-5")

    st.divider()
    top_k = st.slider("Retrieved Reference Chunks", 1, 20, 8)
    batch_size = st.slider(
        "Batch Size per API Call",
        10,
        25,
        20,
        help="Smaller batches keep BTL balance tighter.",
    )
    st.caption(
        "Tip: Share Source as **Viewer** and Destination as **Editor** with:\n"
        f"`{st.secrets['gcp_service_account']['client_email']}`"
    )

    st.divider()
    st.subheader("Gemini Token Usage (Session)")
    u = st.session_state["token_usage"]
    tcol1, tcol2 = st.columns(2)
    tcol1.metric("Input Tokens", f"{u['input_tokens']:,}")
    tcol2.metric("Output Tokens", f"{u['output_tokens']:,}")
    st.caption(
        f"Total: **{u['total_tokens']:,}** tokens "
        f"(Thinking: {u['thinking_tokens']:,}) across **{u['calls']}** API call(s)"
    )
    if st.button("Reset Token Counter"):
        st.session_state["token_usage"] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
        }
        st.rerun()

# --- 4. Main Dashboard: Drive Folders Expander ---
st.title("Self-Upgrading Question Bank Generator (RAG + BTL)")

with st.expander("Google Drive Folders & Sync", expanded=True):
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        source_raw = st.text_input(
            "Source Folder URL or ID (Original Reference Docs)",
            value=st.secrets.get("DRIVE_FOLDER_ID", ""),
            help="Paste the full Drive folder URL or just the folder ID. Read-only access is sufficient.",
        )
    with dcol2:
        dest_raw = st.text_input(
            "Destination Folder URL or ID (Updated QBs)",
            value=st.secrets.get("DEST_DRIVE_FOLDER_ID", ""),
            help="Paste the full Drive folder URL or just the folder ID. Requires Editor access for the service account.",
        )

    source_folder_id = extract_drive_folder_id(source_raw)
    dest_folder_id = extract_drive_folder_id(dest_raw)

    if st.button("Sync & Index Source Files"):
        if not source_folder_id:
            st.warning("Paste your Source Google Drive folder URL or ID above.")
        else:
            with st.spinner("Scanning original manuscripts in Google Drive..."):
                i, s = sync_drive_folder(source_folder_id)
            st.success(f"Done! Indexed: {i} new/updated | Skipped: {s} unchanged")

with st.expander("Upload or Link SLM ZIP File (Multiple Chapters)", expanded=False):
    zcol1, zcol2 = st.columns(2)
    with zcol1:
        uploaded_zip = st.file_uploader("Upload SLM Chapter ZIP", type=["zip"])
        if uploaded_zip and st.button("Index Uploaded ZIP"):
            with st.spinner(f"Extracting and indexing {uploaded_zip.name}..."):
                zi, zs = index_zip_bytes(uploaded_zip.getvalue(), uploaded_zip.name, doc_type="slm")
            st.success(f"ZIP Done! Indexed: {zi} chapter file(s) | Skipped: {zs}")

    with zcol2:
        zip_url = st.text_input("Or paste a direct ZIP URL (or Drive file link)")
        if zip_url and st.button("Download & Index ZIP URL"):
            with st.spinner("Downloading ZIP..."):
                dl_url = zip_url.strip()
                m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", dl_url)
                if m:
                    dl_url = f"https://drive.google.com/uc?export=download&id={m.group(1)}"
                r = requests.get(dl_url, timeout=60)
                r.raise_for_status()
                zi, zs = index_zip_bytes(r.content, "linked_slm.zip", doc_type="slm")
            st.success(f"ZIP URL Done! Indexed: {zi} chapter file(s) | Skipped: {zs}")

# --- 5. Multi-Set, Batched BTL-Targeted QB Generation ---
col1, col2 = st.columns(2)
with col1:
    doc_type = st.selectbox("Reference Filter (Source Docs)", ["All", "slm", "mcq", "qb", "misconceptions"])
    topic = st.text_input("Topic / Concept", value="Statistical Analysis")
with col2:
    selected_btls = st.multiselect(
        "Target Bloom's Taxonomy Levels (BTL)",
        options=list(BTL_LEVELS.keys()),
        default=list(BTL_LEVELS.keys()),
    )
    scol1, scol2 = st.columns(2)
    with scol1:
        num_q = st.number_input("Questions per Set", min_value=1, max_value=300, value=60, step=10)
    with scol2:
        num_sets = st.number_input("Number of Sets", min_value=1, max_value=5, value=1, step=1)

if "generated_sets" not in st.session_state:
    st.session_state["generated_sets"] = {}

if st.button("Retrieve Context & Generate QB Sets", type="primary"):
    if not selected_btls:
        st.warning("Please select at least one Bloom's Taxonomy Level (BTL).")
    elif not active_api_key.strip():
        st.warning(f"Please enter your **{ai_provider}** API key in the sidebar first.")
    else:
        dt = None if doc_type == "All" else doc_type
        with st.spinner("Retrieving relevant context from all reference documents..."):
            hits = retrieve_context(topic, doc_type=dt, top_k=top_k)

        if not hits:
            st.warning("No matching chunks found. Click 'Sync & Index Source Files' above first.")
        else:
            context_block = "\n\n".join(
                f"[{h['doc_type'].upper()} | {h['source'].upper()} | {h['subject']}]\n{h['text']}" for h in hits
            )
            with st.expander(f"Retrieved Reference Context ({len(hits)} chunks)", expanded=False):
                st.text(context_block)

            btl_instructions = "\n".join(f"- {lvl}: {BTL_LEVELS[lvl]}" for lvl in selected_btls)
            total_batches_per_set = (num_q + batch_size - 1) // batch_size
            total_steps = num_sets * total_batches_per_set
            progress_bar = st.progress(0, text="Starting batched QB generation...")

            all_sets = {}
            seen_stems = []
            step_idx = 0

            for s_num in range(1, num_sets + 1):
                set_parts = []
                q_start = 1
                remaining = num_q

                while remaining > 0:
                    current_count = min(batch_size, remaining)
                    q_end = q_start + current_count - 1
                    step_idx += 1
                    progress_bar.progress(
                        step_idx / total_steps,
                        text=f"Generating Set {s_num}/{num_sets} — Questions {q_start}–{q_end} of {num_q}...",
                    )

                    avoid_block = ""
                    if seen_stems:
                        recent = "\n".join(f"- {st_line}" for st_line in seen_stems[-60:])
                        avoid_block = (
                            "\nAVOID DUPLICATING THESE PREVIOUSLY GENERATED QUESTIONS:\n"
                            f"{recent}\n"
                        )

                    prompt = f"""You are an expert academic assessment designer creating a Question Bank (QB).
This is **Set {s_num}**, Questions **Q{q_start} through Q{q_end}** ({current_count} MCQs total) on the topic "{topic}".

BLOOM'S TAXONOMY REQUIREMENT:
Distribute these {current_count} questions as evenly as possible across ALL of the following selected BTL levels:
{btl_instructions}
{avoid_block}
Use the reference context below (incorporate any misconceptions as plausible distractors).
Number each question sequentially from Q{q_start} to Q{q_end}.
For each MCQ provide:
- Question Stem
- Options A, B, C, D
- Correct Answer
- BTL Level & brief Justification
- Explanation (why the correct option is right and why key distractors are wrong)

REFERENCE CONTEXT:
{context_block}
"""
                    try:
                        batch_text = generate_with_ai(ai_provider, active_model, prompt, active_api_key)
                    except Exception as e:
                        st.error(f"API error on Set {s_num}, Q{q_start}–Q{q_end}: {e}")
                        break

                    set_parts.append(batch_text)
                    seen_stems.extend(extract_stems(batch_text))
                    q_start += current_count
                    remaining -= current_count

                    if step_idx < total_steps:
                        time.sleep(1.5)

                all_sets[f"Set {s_num}"] = "\n\n---\n\n".join(set_parts)

            progress_bar.empty()
            st.session_state["generated_sets"] = all_sets
            st.success(f"Completed generating {len(all_sets)} set(s) of up to {num_q} MCQs each!")

# --- 6. Preview, Download, Save to Destination Drive & Self-Upgrade ---
if st.session_state["generated_sets"]:
    st.divider()
    set_names = list(st.session_state["generated_sets"].keys())
    tabs = st.tabs(set_names)

    for tab, s_name in zip(tabs, set_names):
        with tab:
            content = st.session_state["generated_sets"][s_name]
            safe_topic = "".join(c if c.isalnum() or c in "_-" else "_" for c in topic.lower())
            safe_set = s_name.lower().replace(" ", "_")
            stamp = datetime.now().strftime("%Y%m%d_%H%M")
            fname = f"QB_{safe_topic}_{safe_set}_{stamp}.docx"

            d_col1, d_col2 = st.columns([1, 2])
            with d_col1:
                st.download_button(
                    label=f"Download {s_name} (.docx)",
                    data=build_docx_bytes(f"{topic} - {s_name}", content),
                    file_name=fname,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"dl_{safe_set}",
                )
            with d_col2:
                if st.button(f"Save {s_name} to Destination Drive & Self-Upgrade", key=f"save_{safe_set}"):
                    if not dest_folder_id:
                        st.warning("Paste your Destination folder URL or ID in the 'Google Drive Folders & Sync' panel above.")
                    else:
                        with st.spinner(f"Uploading {fname} to Destination Drive & upgrading RAG store..."):
                            uploaded = upload_qb_docx_to_drive(dest_folder_id, fname, content)
                            index_approved_text(uploaded["id"], "qb", safe_topic, content)
                        st.success(f"Saved **{uploaded['name']}** to Destination Drive and indexed into RAG store!")
