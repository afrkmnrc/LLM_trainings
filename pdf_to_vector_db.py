import requests
import fitz  # PyMuPDF


# 1) Local PDF file path
PDF_PATH = "news.pdf"

# 2) Read PDF bytes from local file
with open(PDF_PATH, "rb") as f:
    pdf_bytes = f.read()

print("Loaded local PDF bytes:", len(pdf_bytes))

# 3) Open PDF from memory and extract raw text
doc = fitz.open(stream=pdf_bytes, filetype="pdf")

all_text = ""  # we will keep everything here (for later RAG steps)

print("\n" + "=" * 80)
print("RAW EXTRACTED TEXT")
print("=" * 80)

for page_index in range(len(doc)):
    page = doc[page_index]
    page_text = page.get_text("text")  # raw text extraction
    all_text += f"\n\n===== PAGE {page_index + 1} =====\n\n{page_text}"

    # print per page for training visibility
    print(f"\n\n===== PAGE {page_index + 1} =====\n")
    print(page_text)

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)

########################################################################################################################
########################################################################################################################
########################################################################################################################
# 4) Chunk the extracted text by character length (for RAG)
MAX_CHARS = 500
OVERLAP = 75
WORD_SENSITIVITY = True  # if True, avoid cutting words at chunk boundaries

clean_text = " ".join(all_text.split())  # normalize whitespace (simple)
chunks = []

start = 0
while start < len(clean_text):
    end = min(len(clean_text), start + MAX_CHARS)

    # OPTIONAL: avoid cutting words at the end boundary
    if WORD_SENSITIVITY and end < len(clean_text):
        # If we are in the middle of a word, move `end` left to the previous space
        if clean_text[end - 1].isalnum() and clean_text[end].isalnum():
            new_end = clean_text.rfind(" ", start, end)
            # only apply if we found a space and it doesn't make the chunk too tiny
            if new_end != -1 and (new_end - start) > 50:
                end = new_end

    chunk = clean_text[start:end]
    chunks.append(chunk)

    if end == len(clean_text):
        break

    start = max(0, end - OVERLAP)  # overlap

    # OPTIONAL: avoid starting in the middle of a word
    if WORD_SENSITIVITY and start > 0:
        prev_space = clean_text.rfind(" ", 0, start)
        if prev_space != -1:
            start = prev_space + 1

print("\n" + "=" * 80)
print("CHUNKING RESULT")
print("=" * 80)
print("Total chunks:", len(chunks))

# show first 3 chunks
for i in range(min(3, len(chunks))):
    print(f"\n--- CHUNK {i+1} ---")
    print(chunks[i])
########################################################################################################################
########################################################################################################################
# 5) Create RAG-ready records (metadata + text)
import hashlib
import json

# stable unique id for this PDF (same PDF bytes -> same doc_id)
doc_id = hashlib.sha1(pdf_bytes).hexdigest()

rag_docs = []
for idx, t in enumerate(chunks):
    rag_docs.append({
        "doc_id": doc_id,
        "source": PDF_PATH,
        "chunk_id": idx + 1,
        "text": t,
    })

print("\n" + "=" * 80)
print("RAG DOCS PREVIEW")
print("=" * 80)
print("doc_id:", doc_id)
print("records:", len(rag_docs))

for i in range(min(2, len(rag_docs))):
    print(f"\n--- RECORD {i+1} ---")
    print("chunk_id:", rag_docs[i]["chunk_id"])
    print("text_preview:", rag_docs[i]["text"][:200], "...")

# OPTIONAL: save to JSONL (one record per line)
OUT_JSONL = "rag_chunks.jsonl"
with open(OUT_JSONL, "w", encoding="utf-8") as f:
    for r in rag_docs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("\nSaved:", OUT_JSONL)
########################################################################################################################
########################################################################################################################
# 6) Retrieval with Embeddings + Cosine Similarity (Top-3)
# - No vector DB for now
# - We embed all chunks once, then embed the question, then compute cosine similarity.

import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings

# Choose an embedding model (bilingual is good for TR/EN)
emb = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    encode_kwargs={"normalize_embeddings": True},  # cosine-ready (unit vectors)
    model_kwargs={"trust_remote_code": True}
)

print("\n" + "=" * 80)
print("RETRIEVAL DEMO (EMBEDDINGS + COSINE)")
print("=" * 80)

question = input("\nType a question (Turkish is OK): ").strip()

# Embed all chunks (once)
chunk_texts = [r["text"] for r in rag_docs]
chunk_vecs = emb.embed_documents(chunk_texts)  # list[list[float]]
chunk_vecs = np.array(chunk_vecs, dtype=np.float32)

# Embed query
q_vec = np.array(emb.embed_query(question), dtype=np.float32)

# Cosine similarity:
# Because we normalized embeddings, cosine similarity = dot product.
sims = chunk_vecs @ q_vec

# Top-3 indices by similarity
k = 3
top_idx = np.argsort(-sims)[:k]

print("\nTop 3 chunks by cosine similarity:")
for rank, idx in enumerate(top_idx, start=1):
    sim_score = float(sims[idx])
    chunk_id = rag_docs[idx]["chunk_id"]
    print(f"\n--- TOP {rank} | chunk_id={chunk_id} | cosine_sim={sim_score:.4f} ---")
    print(rag_docs[idx]["text"])

########################################################################################################################


########################################################################################################################
# 7) FAISS DB sanity check (built from the SAME rag_docs used in rag_chunks.jsonl)

from langchain_community.vectorstores import FAISS

# Build FAISS from the same texts + metadata we already created
faiss_texts = [r["text"] for r in rag_docs]
faiss_metas = [
    {
        "doc_id": r["doc_id"],
        "source": r["source"],
        "chunk_id": r["chunk_id"],
    }
    for r in rag_docs
]

print("\n" + "=" * 80)
print("FAISS BUILD CHECK")
print("=" * 80)
print("Building FAISS from records:", len(faiss_texts))

vs = FAISS.from_texts(
    texts=faiss_texts,
    embedding=emb,
    metadatas=faiss_metas
)

FAISS_DIR = "faiss_news_hf"
vs.save_local(FAISS_DIR)
print("Saved FAISS index to:", FAISS_DIR)

# Load back and verify
vs2 = FAISS.load_local(FAISS_DIR, emb, allow_dangerous_deserialization=True)

# A quick integrity check: counts should match
print("Loaded FAISS index. Number of docs:", vs2.index.ntotal)
if vs2.index.ntotal != len(rag_docs):
    print("WARNING: FAISS ntotal does not match rag_docs length!")
########################################################################################################################
########################################################################################################################
# Query test with scores
query = input("\nFAISS test query: ").strip()

print("\nTop 3 FAISS hits (with scores):")
try:
    hits = vs2.similarity_search_with_score(query, k=3)
    for rank, (doc, score) in enumerate(hits, start=1):
        # Note: for many vectorstores, 'score' may be distance; smaller can be better.
        # For FAISS in LangChain, this is typically L2 distance unless configured otherwise.
        print(f"\n--- HIT {rank} | score={float(score):.4f} ---")
        print(doc.page_content)
        print("metadata:", doc.metadata)
except Exception as e:
    print("similarity_search_with_score not available, falling back. Error:", e)
    hits = vs2.similarity_search(query, k=3)
    for rank, doc in enumerate(hits, start=1):
        print(f"\n--- HIT {rank} ---")
        print(doc.page_content)
        print("metadata:", doc.metadata)

########################################################################################################################
