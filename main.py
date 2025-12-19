from Agents import chatbot, intent_classifier, news_agent
from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import HuggingFaceEmbeddings

def format_memory_as_text(memory: list) -> str:
    """
    Converts memory list into a single string for LLM consumption.
    Keeps role labels for clarity.
    """
    if not memory:
        return "YOK"

    lines = []
    for m in memory:
        role = m.get("role", "unknown").upper()
        content = m.get("content", "")
        lines.append(f"{role}: {content}")

    return "\n".join(lines)

# Choose an embedding model (bilingual is good for TR/EN)
emb = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    encode_kwargs={"normalize_embeddings": True},  # cosine-ready (unit vectors)
    model_kwargs={"trust_remote_code": True}
)
FAISS_DIR = "faiss_news_hf"
vs = FAISS.load_local(FAISS_DIR, emb, allow_dangerous_deserialization=True)


def retrieve_context_rag(user_input: str,vs,topn=5) -> list:
    """
    TODO: Burayı kendi RAG fonksiyonunla değiştir.
    ÇIKTI: list[str] (news_agent bunu zaten stringe normalize ediyor)
    """
    hits = vs.similarity_search_with_score(user_input, k=topn)
    contexts = []

    for rank, (doc, score) in enumerate(hits, start=1):
        # Note: for many vectorstores, 'score' may be distance; smaller can be better.
        # For FAISS in LangChain, this is typically L2 distance unless configured otherwise.
        print(f"\n--- HIT {rank} | score={float(score):.4f} ---")
        print(doc.page_content)
        print("metadata:", doc.metadata)

        if doc.page_content and isinstance(doc.page_content, str):
            contexts.append(doc.page_content.strip())

    return contexts


# -----------------------------
# Router / Pipeline
# -----------------------------
OUT_OF_CONTENT_MSG = (
    "Bu asistan yalnızca iş dünyası / ekonomi / şirket / finans kapsamındaki sorulara yardımcı oluyor. "
    "İstersen sorunu business odağında yeniden sorabilirsin."
)

BAD_CONTENT_MSG = (
    "Bu dili kullanmadan devam edelim. İş dünyası / ekonomi / şirket / finans konularında yardımcı olabilirim."
)


def run_chat_pipeline():
    """
    Terminal üzerinden sürekli soru-cevap alır, memory kaydeder, intent'e göre route eder.
    """
    memory = []  # [{"role":"user"|"assistant","content":"..."}]

    print("Chat başladı. Çıkmak için: exit / quit")

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Görüşmek üzere!")
            break

        # Keep only last 5 conversation messages
        if len(memory) > 5:
            memory = memory[-5:]

        memory_text = format_memory_as_text(memory)
        #print("Formatted memory for LLM:\n", memory_text)
        # 1) Intent classifier
        intent = intent_classifier.intent_classifier(user_input, memory_text)
        print("Classified intent:", intent)

        # 2) Route by intent
        if intent == "out_of_content":
            assistant_msg = OUT_OF_CONTENT_MSG

        elif intent == "bad_content":
            assistant_msg = BAD_CONTENT_MSG

        elif intent == "daily":
            assistant_msg = chatbot.daily_chatbot(user_input, memory_text)

        elif intent == "in_content":
            # 2.1) RAG retrieve
            ctx_list = retrieve_context_rag(user_input,vs,topn=5)

            # 2.2) News agent
            news = news_agent.news_chatbot(user_input, ctx_list, memory_text)
            assistant_msg = news.get("answer", "").strip()
            if not assistant_msg:
                assistant_msg = (
                    "Bağlamda bu soruya yanıt verecek net bilgi bulamadım. "
                    "Sorunu biraz daha spesifik (şirket/olay/tarih) sorabilir misin?"
                )

        else:
            # fallback safety
            assistant_msg = OUT_OF_CONTENT_MSG

        # 3) Print + record memory
        print(f"Assistant: {assistant_msg}")
        memory.append({"role": "user", "content": user_input})
        memory.append({"role": "assistant", "content": assistant_msg})


# Optional: if you want to run directly
if __name__ == "__main__":
    run_chat_pipeline()
