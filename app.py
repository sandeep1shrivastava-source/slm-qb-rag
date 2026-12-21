import io
import re
import sqlite3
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

# --- 2. Config & Helpers ---
DB_PATH = "rag_store.db"
EMBED_MODEL = "text-embedding-004"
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
    # Auto-upgrade older rag_store.db files missing the 'source' column
    try:
        conn.execute("ALTER TABLE chunks ADD COLUMN source TEXT DEFAULT 'original'")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    return conn


def get_embedding(text: str) -> np.ndarray:
    res = gemini_client.models.embed_content(model=EMBED_MODEL, contents=text)
    vec = np.array(res.embeddings[0].values, dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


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

        indexed, skipped = 0, 0
        for f in results.get("files", []):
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
            if mime == "application/vnd.google-apps.document":
                req = service.files().export_media(fileId=fid, mimeType="text/plain")
                mime = "text/plain"
            else:
                req = service.files().get_media(fileId=fid, supportsAllDrives=True)
            downloader = MediaIoBaseDownload(buf, req)
            done = False
            while not done:
                _, done = downloader.next_chunk()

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


def retrieve_context(query: str, doc_type: str = None, top_k: int = 5):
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


# --- 3. Sidebar (Account & Retrieval Settings) ---
with st.sidebar:
    st.write(f"Signed in as **{st.user.name}**")
    if st.button("Log out"):
        st.logout()
    st.divider()
    top_k = st.slider("Retrieved Reference Chunks", 1, 12, 5)
    st.caption(
        "Tip: Share Source as **Viewer** and Destination as **Editor** with:\n"
        f"`{st.secrets['gcp_service_account']['client_email']}`"
    )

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

# --- 5. BTL-Targeted QB Generation ---
col1, col2 = st.columns(2)
with col1:
    doc_type = st.selectbox("Reference Filter (Source Docs)", ["All", "slm", "mcq", "qb", "misconceptions"])
    topic = st.text_input("Topic / Concept", value="photosynthesis")
with col2:
    selected_btls = st.multiselect(
        "Target Bloom's Taxonomy Levels (BTL)",
        options=list(BTL_LEVELS.keys()),
        default=list(BTL_LEVELS.keys()),  # Defaults to all 6 levels; remove any you don't need
    )
    num_q = st.number_input("Number of QB MCQs to Generate", 1, 30, 6)

if "last_qb_output" not in st.session_state:
    st.session_state["last_qb_output"] = ""

if st.button("Retrieve Context & Generate QB", type="primary"):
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

        prompt = f"""You are an expert academic assessment designer creating a Question Bank (QB).
Generate {num_q} high-quality Multiple Choice Questions (MCQs) on the topic "{topic}".

BLOOM'S TAXONOMY REQUIREMENT:
{BTL_LEVELS[btl_choice]}

Use the reference context below (incorporate any misconceptions as plausible distractors).
For each MCQ provide:
- Question Stem
- Options A, B, C, D
- Correct Answer
- BTL Level & brief Justification
- Explanation (explaining why the correct option is right and why key distractors are wrong)

REFERENCE CONTEXT:
{context_block}
"""
        with st.spinner(f"Generating {num_q} QB MCQs ({btl_choice}) with Gemini..."):
            resp = gemini_client.models.generate_content(model=GEN_MODEL, contents=prompt)
            st.session_state["last_qb_output"] = resp.text

if st.session_state["last_qb_output"]:
    st.subheader("Generated Question Bank (QB)")
    st.markdown(st.session_state["last_qb_output"])

# --- 6. Save Updated QB Manuscript to Destination Drive & Self-Upgrade ---
st.divider()
st.subheader("Save Updated QB Manuscript to Destination Drive")
edited_qb = st.text_area(
    "Review / Edit Approved QB Content (saved as .docx in Destination Drive & re-indexed)",
    value=st.session_state["last_qb_output"],
    height=200,
)

if st.button("Save Updated QB to Destination & Self-Upgrade"):
    if not edited_qb.strip():
        st.warning("No QB content to save.")
    elif not dest_folder_id:
        st.warning("Please paste your Destination folder URL or ID in the 'Google Drive Folders & Sync' panel above.")
    else:
        safe_topic = "".join(c if c.isalnum() or c in "_-" else "_" for c in topic.lower())
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        fname = f"QB_{safe_topic}_{stamp}.docx"
        with st.spinner(f"Uploading {fname} to Destination Drive & upgrading RAG store..."):
            uploaded = upload_qb_docx_to_drive(dest_folder_id, fname, edited_qb)
            index_approved_text(uploaded["id"], "qb", safe_topic, edited_qb)
        st.success(f"Saved **{uploaded['name']}** to Destination Drive and indexed into RAG store!")
