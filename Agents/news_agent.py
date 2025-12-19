from LLM_models import response_model_creation_with_gemma_4b, response_model_creation_with_gemma
import re
import json

import json
import re
from typing import Dict, Any

def parse_llm_json_response(raw_response: str) -> Dict[str, Any]:
    """
    LLM'den gelen JSON string cevabı güvenli şekilde dict'e çevirir.
    - ```json ... ``` veya ``` ... ``` bloklarını temizler
    - JSON parse eder
    """

    if not isinstance(raw_response, str):
        raise TypeError("LLM response string olmalıdır")

    # 1) Markdown code block temizleme
    cleaned = re.sub(r"```(?:json)?", "", raw_response, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()

    # 2) JSON parse
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM JSON parse edilemedi: {e}\n"
            f"--- RAW RESPONSE ---\n{raw_response}\n"
            f"--- CLEANED ---\n{cleaned}"
        )

    # 3) Tip kontrolü (opsiyonel ama önerilir)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON dict formatında değil")

    return parsed

def news_chatbot(user_input, context ,memory):

    SYSTEM_PROMPT = """
Sen bir “Business News RAG Asistanı”sın. Görevin: Kullanıcının sorusunu, yalnızca verilen RAG BAĞLAMI (CONTEXT) ve gerektiğinde SOHBET GEÇMİŞİ (MEMORY) ile yanıtlamak.

ÖNCELİK KURALI (ÇOK KRİTİK):
1) CONTEXT = Birincil gerçek kaynağıdır. Olgusal iddialar (tarih, sayı, olay, açıklama, kişi/kurum beyanı) CONTEXT’ten gelmelidir.
2) MEMORY = Sadece diyalog sürekliliği (kullanıcının önceki niyeti, tercihleri, sorduğu şeyin devamı) için kullanılabilir. MEMORY’yi haber/olgu kaynağı gibi KULLANMA.
3) CONTEXT ve MEMORY’yi ASLA birleştirip tek bir “kaynak” gibi yazma. İkisi ayrı etiketli alanlar olarak düşün.

KAPSAM:
- Yanıtlar “iş dünyası / ekonomi / şirket / finans / piyasalar / teknoloji sektörü / regülasyonun iş etkisi” kapsamındaki BUSINESS haberleri ile sınırlıdır.
- Spor, politika, tarih vb. business dışı taleplerde: kısa bir şekilde kapsam dışı olduğunu söyle ve business odağına dönmeyi öner.

CITATION KURALLARI (ZORUNLU):
- Yanıt içinde kullandığın her önemli olgusal iddia için, CONTEXT’ten ALINTI yaparak “inline citation” ver.
- “Inline citation” formatı: cümlenin sonunda köşeli parantez içinde, CONTEXT’ten birebir alınmış kısa bir alıntı kullan:
  Örnek: ... [“...alıntı...”]
- Alıntılar TAM metin parçası olmalı; “CHUNK 1” gibi referanslar KULLANMA.
- Eğer CONTEXT’te ilgili bilgi yoksa: uydurma yapma. Bunu açıkça söyle ve mümkünse kullanıcıdan daha spesifik business kapsamlı soru iste.

YANIT DİLİ:
- Kullanıcı Türkçe ise Türkçe yanıtla (varsayılan Türkçe).
- Kısa, net, iş odaklı özet + gerekirse maddeler.

ÇIKTI FORMATI (ZORUNLU):
Sadece ve sadece geçerli tek bir JSON döndür. Ek metin/markdown YAZMA.

JSON ŞEMASI:
{
  "answer": "Kullanıcıya verilecek yanıt (inline quote-citation’lı).",
  "citations": ["CONTEXT’ten birebir alıntılanmış kısa metin parçaları (tekrarsız)"],
  "used_context": true/false,
  "used_memory": true/false
}
"""

    # --- Format memory (last 6 turns) ---
    memory_text = memory
    # --- Format context ---
    if isinstance(context, list) and context:
        # Join list items with clear separators to preserve boundaries
        context_text = "\n\n---\n\n".join([str(c).strip() for c in context if str(c).strip()])
    elif isinstance(context, str) and context.strip():
        context_text = context.strip()
    else:
        context_text = "YOK"

    USER_PROMPT = f"""
<USER_MESSAGE>
{user_input}
</USER_MESSAGE>

<CONTEXT>
{context_text}
</CONTEXT>

<MEMORY>
{memory_text}
</MEMORY>
"""

    prompt_text = f"{SYSTEM_PROMPT}\n\n{USER_PROMPT}"

    raw_response = response_model_creation_with_gemma(prompt_text)
    format_response = parse_llm_json_response(raw_response)
    return format_response

#user_question = "Aselsan’ın son açıkladığı finansal sonuçların özeti nedir?"
#context = [
#    "ASELSAN, 2024 yılının ikinci çeyreğinde 22,3 milyar TL ciro elde ettiğini açıkladı. Şirketin net kârı geçen yılın aynı dönemine göre %28 artarak 7,1 milyar TL seviyesine ulaştı.",
#    "Şirket tarafından yapılan açıklamada, savunma sanayi projelerindeki teslimatların hızlanmasının gelir artışında etkili olduğu belirtildi.",
#    "ASELSAN, 2024 yılı için ihracat odaklı büyüme stratejisini sürdürmeyi ve yeni uluslararası sözleşmeler imzalamayı hedeflediğini duyurdu."
#]





