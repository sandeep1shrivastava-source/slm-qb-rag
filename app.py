import io
import sqlite3
import numpy as np
import pymupdf
from docx import Document
import streamlit as st
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google import genai

st.set_page_config(page_title="SLM QB Generator (Cloud RAG)", layout="wide")

# --- 1. Google OAuth Login Gate ---
if not st.user.is_logged_in:
    st.title("SLM QB Generator (RAG)")
    st.info("Please sign in with your Google account to access the Question Bank Generator.")
    if st.button("Sign in with Google", type="primary"):
        st.login()
    st.stop()

# --- 2. Initialize Gemini & Drive Clients ---
DB_PATH = "rag_store.db"
EMBED_MODEL = "text-embedding-004"
GEN_MODEL = "gemini-2.5-flash"

gemini_client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def get_drive_service():
    creds = service_account.Credentials.from_service_account_info(
        dict(st.secrets["gcp_service_account"]),
        scopes=["https://www.googleapis.com/auth/drive.readonly"],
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
            text TEXT,
            embedding BLOB
        )
    """)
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

            # Download binary or export Google Docs
            buf = io.BytesIO()
            if mime == "application/vnd.google-apps.document":
                req = service.files().export_media(fileId=fid, mimeType="text/plain")
                mime = "text/plain"
            else:
                req = service.files().get_media(fileId=fid)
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
                    "INSERT INTO chunks (file_id, doc_type, subject, text, embedding) VALUES (?, ?, ?, ?, ?)",
                    (fid, doc_type, name.rsplit(".", 1)[0], ch, vec.tobytes()),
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
    sql = "SELECT doc_type, subject, text, embedding FROM chunks"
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
    for d_type, subj, text, blob in rows:
        emb = np.frombuffer(blob, dtype=np.float32)
        scored.append((float(np.dot(q_vec, emb)), {"doc_type": d_type, "subject": subj, "text": text}))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


# --- 3. Sidebar & Main UI ---
with st.sidebar:
    st.write(f"Signed in as **{st.user.name}**")
    if st.button("Log out"):
        st.logout()
    st.divider()
    st.header("Google Drive Sync")
    folder_id = st.text_input("Drive Folder ID", value=st.secrets.get("DRIVE_FOLDER_ID", ""))
    if st.button("Sync & Index Drive Files"):
        if not folder_id:
            st.warning("Enter your Google Drive Folder ID.")
        else:
            with st.spinner("Scanning Google Drive..."):
                i, s = sync_drive_folder(folder_id)
            st.success(f"Done! Indexed: {i} new/updated | Skipped: {s} unchanged")
    top_k = st.slider("Retrieved Chunks", 1, 10, 4)

st.title("Self-Upgrading Question Bank Generator (Cloud RAG)")
col1, col2 = st.columns(2)
with col1:
    doc_type = st.selectbox("Filter by Document Type", ["All", "slm", "mcq", "qb", "misconceptions"])
    topic = st.text_input("Topic / Concept", value="photosynthesis")
with col2:
    num_q = st.number_input("Number of MCQs", 1, 30, 5)

if st.button("Retrieve Context & Generate MCQs", type="primary"):
    dt = None if doc_type == "All" else doc_type
    with st.spinner("Retrieving relevant context..."):
        hits = retrieve_context(topic, doc_type=dt, top_k=top_k)

    if not hits:
        st.warning("No matching chunks found. Click 'Sync & Index Drive Files' in the sidebar first.")
    else:
        context_block = "\n\n".join(f"[{h['doc_type'].upper()} | {h['subject']}]\n{h['text']}" for h in hits)
        with st.expander(f"Retrieved Context ({len(hits)} chunks)", expanded=False):
            st.text(context_block)

        prompt = f"""Generate {num_q} high-quality Multiple Choice Questions (MCQs) on "{topic}".
Use the reference context below (incorporate misconceptions as plausible distractors).
For each MCQ provide: Question stem, Options A-D, Correct Answer, and a brief Explanation.

REFERENCE CONTEXT:
{context_block}
"""
        with st.spinner(f"Generating {num_q} MCQs with Gemini..."):
            resp = gemini_client.models.generate_content(model=GEN_MODEL, contents=prompt)
            st.subheader("Generated MCQs")
            st.markdown(resp.text)