
chunk1 = ["""
The history of the Roman civilization is a vast and intricate tale that begins with its legendary origins and unfolds 
through centuries of political evolution, military conquest, cultural flourishing, and eventual decline, leaving a 
profound legacy that shaped the Western world. """]


text = """

The history of the Roman civilization is a vast and intricate tale that begins with its legendary origins and unfolds 
through centuries of political evolution, military conquest, cultural flourishing, and eventual decline, leaving a 
profound legacy that shaped the Western world. 

profound legacy that shaped the Western world. According to Roman mythology, the city of Rome was founded by the 
twin brothers Romulus and Remus, who were said to have been raised by a she-wolf after being abandoned on the Tiber River. 
Romulus ultimately became 


the first king after a dispute that led to Remus's death, marking the start of the Roman Kingdom 
around the 8th century BCE. The early monarchy was characterized by a series of kings who established foundational 
institutions and expanded the settlement from a small village into a growing city-state. Around 509

BCE, the Romans 
overthrew their last king and established the Roman Republic, a complex system of government that balanced power among 
elected magistrates, the Senate, and popular assemblies. The Republic was marked by a rigid social hierarchy dominated 
by patricians, the aristocratic class, and plebeians, the common citizens, who gradually gained political rights through 
struggle and reform. The Senate, composed mainly of patricians, was the central governing body, wielding significant 
influence over legislation and foreign policy. During the Republic, Rome engaged in numerous wars that expanded its 
territory and influence across the Italian peninsula and beyond. Notable conflicts include the Punic Wars against 
Carthage, which saw Rome emerge as
 
 a dominant Mediterranean power. The Republic also faced internal challenges, 
including class conflict and political rivalries that sometimes erupted into violence. The late Republic witnessed the 
rise of influential generals and politicians such as Julius Caesar, whose military successes and populist reforms 
challenged the traditional Republican order. Caesar's crossing of the Rubicon River in 49 BCE sparked a civil war, 
culminating in his dictatorship and assassination in 44 BCE. His death precipitated further turmoil, eventually 
leading to the rise of his adopted heir, Octavian, who became Augustus, the first Roman Emperor. Augustus established 
the Roman Empire, centralizing authority and initiating the Pax Romana, a period of relative peace and stability that 
lasted for over two centuries. Under 

imperial rule, Rome expanded its borders to encompass vast territories across Europe, 
North Africa, and the Middle East. The Empire was renowned for its architectural and engineering achievements, including 
roads, aqueducts, amphitheaters, and monumental buildings such as the Colosseum. Roman law, literature, philosophy, and 
art flourished, influencing Western culture profoundly. However, the Empire faced significant challenges over time, 
including economic difficulties, military pressures from barbarian tribes, political corruption, and internal divisions. 
The decline of the Western Roman Empire culminated in the 5th century CE with the sack of Rome and the deposition of the 
last emperor, Romulus Augustulus, in 476 C

E. Despite its fall, the Roman civilization left an enduring legacy through its 
contributions to law, governance, language, architecture, and culture, which continue to resonate in modern societies 
around the world."""

# --- very simple chunking ---
chunk_size = 150
chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

for i, c in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---\n{c}")

# --- chunking with sentence seperation ---
import re
sentences = re.split(r'(?<=[.!?])\s+', text)
chunks = []
cur = ""
for s in sentences:
    if len(cur) + len(s) < 150:
        cur += " " + s
    else:
        chunks.append(cur.strip())
        cur = s
if cur: chunks.append(cur)

for i, c in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---\n{c}")
#######
import re
# params
MAX_LEN = 150          # max characters per chunk
SENTENCE_OVERLAP = 1   # how many sentences to overlap between chunks

# sentence split
sentences = re.split(r'(?<=[.!?])\s+', text)

chunks = []
cur_sentences = []
cur_len = 0

for s in sentences:
    s = s.strip()
    if not s:
        continue

    # if adding this sentence exceeds max length, flush current chunk
    if cur_len + len(s) + (1 if cur_sentences else 0) > MAX_LEN:
        if cur_sentences:
            chunks.append(" ".join(cur_sentences))

        # start new chunk with overlap
        if SENTENCE_OVERLAP > 0 and chunks:
            # take last N sentences from previous chunk's sentence list
            # NOTE: we don't have sentence lists stored, so we reuse from cur_sentences
            # → better: keep overlap from the previous cur_sentences before resetting
            overlap = cur_sentences[-SENTENCE_OVERLAP:]
            cur_sentences = overlap + [s]
        else:
            cur_sentences = [s]

        cur_len = sum(len(x) for x in cur_sentences) + (len(cur_sentences) - 1)
    else:
        # keep adding to current chunk
        if cur_sentences:
            cur_len += 1  # space
        cur_sentences.append(s)
        cur_len += len(s)

# flush last chunk
if cur_sentences:
    chunks.append(" ".join(cur_sentences))

for i, c in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---\n{c}")

# --- chunking with overlap ---
chunk_size = 150
overlap = 40

chunks = []
for i in range(0, len(text), chunk_size - overlap):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

for i, c in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---\n{c}")

#----------------------------------------- CREATE VECTOR STORE with OpenAI -----------------------------------------

'''
Denediğimiz teknikler --> direct chunking --> character based chunking 150
Sentence Aware chunking --> cümle bazlı chunking
Chunking with overlap --> overlap ile chunking --> bir önceki chunkın sonundan overlap kadar cümleyi/kelimeyi alıp yeni chunka ekliyoruz.

------------------------------------------------------------------------------------------------------------------------

Research Chunking
semantic chunking ?
agentic chunking ?
Topic Aware chunking --> Heading1 ,2 ,3 ,4

------------------------------------------------------------------------------------------------------------------------
Retrieval Augmented Generation (RAG) --> embedding model  --> numeric
FAISS (meta) --> Vector DB
'''

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # demo-only; avoids abort
os.environ["OMP_NUM_THREADS"] = "1"           # reduce thread fights
import os
# assume you already have: chunks = ["...", "...", ...]
OPENAI_API_KEY= "YOUR OPENAI API KEY HERE"
emb = OpenAIEmbeddings(model="text-embedding-3-small",api_key=OPENAI_API_KEY)

# build index
vs = FAISS.from_texts(texts=chunks,
                      embedding=emb,
                      metadatas=[{"chunk_id": i} for i in range(len(chunks))])

# persist
vs.save_local("faiss_roma")



# later / elsewhere — load and query
vs = FAISS.load_local("faiss_roma", emb, allow_dangerous_deserialization=True)



query = "Who were the legendary founders of Rome?"

docs = vs.similarity_search(query, k=3)
for d in docs:
    print("\n--- hit ---")
    print(d.page_content)
    print(d.metadata)


#----------------------------------------- END VECTOR STORE OpenAI-----------------------------------------
#----------------------------------------- CREATE VECTOR STORE with Huggingface -----------------------------------------

from typing import Dict, Any
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Safe HF cache resolution: use $HF_HOME if set, else default to ~/.cache/huggingface
HF_CACHE_DIR = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))

_emb_cache: Dict[
    str, Any
] = {}  # key: model_type -> OpenAIEmbeddings/HuggingFaceEmbeddings instance


emb = HuggingFaceEmbeddings(
            model_name="google/embeddinggemma-300m", cache_folder=HF_CACHE_DIR
        )


# build index
vs = FAISS.from_texts(texts=chunks,
                      embedding=emb,
                      metadatas=[{"chunk_id": i} for i in range(len(chunks))])

# persist
vs.save_local("faiss_roma_gemma")

# later / elsewhere — load and query
vs = FAISS.load_local("faiss_roma_gemma", emb, allow_dangerous_deserialization=True)
query = "Who were the legendary founders of Rome?"

docs = vs.similarity_search(query, k=5)
for d in docs:
    print("\n--- hit ---")
    print(d.page_content)
    print(d.metadata)
#----------------------------------------- CREATE VECTOR STORE with Huggingface -----------------------------------------

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(
    model_name="Lajavaness/bilingual-embedding-large",
    encode_kwargs={"normalize_embeddings": True},  # cosine-ready
    model_kwargs={"trust_remote_code": True}       # 👈 this allows custom model code
)

vs = FAISS.from_texts(
    texts=chunks,
    embedding=emb,
    metadatas=[{"chunk_id": i} for i in range(len(chunks))]
)

vs.save_local("faiss_roma_hf")

vs = FAISS.load_local("faiss_roma_hf", emb, allow_dangerous_deserialization=True)
for d in vs.similarity_search("Who were the legendary founders of Rome?", k=3):
    print("\n--- hit ---")
    print(d.page_content)
    print(d.metadata)

