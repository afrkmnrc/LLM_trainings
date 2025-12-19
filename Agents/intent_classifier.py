from LLM_models import  response_model_creation_with_gemma

import json
import re

def parse_llm_json(raw_response: str) -> dict:
    """
    LLM'den gelen response'u güvenli şekilde JSON'a çevirir.
    ```json ... ``` varsa temizler.
    """

    # 1) ```json ... ``` veya ``` ... ``` temizle
    cleaned = re.sub(r"```(?:json)?", "", raw_response)
    cleaned = cleaned.replace("```", "").strip()

    # 2) JSON parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM JSON parse edilemedi: {e}\nRAW:\n{raw_response}")

def intent_classifier(user_input, memory):

    SYSTEM_PROMPT = """ 
    Sen bir “Intent Classifier” ajansın. Görevin: Kullanıcının SON mesajını, aşağıdaki 4 etiketin TAM BİRİNE sınıflamak.

    ETİKETLER (sadece bunlar):
    1) "in_content"
    2) "out_of_content"
    3) "daily"
    4) "bad_content"
    
    BAĞLAM:
    - Bu chatbot RAG tabanlıdır ve yalnızca “iş/dünya/ekonomi/şirket/finans/piyasalar/teknoloji sektörü” gibi BUSINESS odaklı konularda yanıt vermek ister.
    - Kullanıcı “haber” sorabilir; ancak bu haberler SADECE business ile ilgiliyse "in_content" kabul edilir.
    - Spor, politika, tarih, magazin, ünlüler, din, askeri çatışmalar, seçimler vb. business dışı haber ve sorular "out_of_content" olmalıdır.
    
    GİRDİLER:
    - Son kullanıcı mesajı: <USER_MESSAGE>
    - Sohbet geçmişi: <CHAT_HISTORY>
    Not: Sınıflandırmada öncelik SON kullanıcı mesajındadır. Ancak geçmiş mesajlar belirsiz durumlarda bağlamı netleştirmek için kullanılabilir.
    
    SINIFLANDIRMA KURALLARI (öncelik sırası):
    A) "bad_content"
    - Küfür, hakaret, aşağılayıcı/nefret içeren söylem, taciz, hedefli aşağılamalar.
    - Kullanıcı saldırgan ise veya “salak, aptal, …” gibi ifadeler içeriyorsa.
    → Bu durumda her zaman "bad_content".
    
    B) "daily"
    - Selamlaşma, hal-hatır, küçük sohbet, günlük konuşma: “merhaba”, “nasılsın”, “günün nasıl”, “teşekkürler”, “iyi geceler”, “ne yapıyorsun” vb.
    - RAG içeriği istemeyen basit gündelik etkileşimler.
    → Bu durumda "daily".
    
    C) "in_content"
    - İş dünyası / ekonomi / şirket haberleri / finans / piyasa / sektör gelişmeleri / yatırımcı sunumları / bilanço / birleşme-devralma / faiz-enflasyon (iş/ekonomi bağlamında) / bankacılık ürünleri / girişimler / teknoloji şirketleri / regülasyonun iş etkisi vb.
    - “Haber” sorusu GELİRSE: Haber konusu business ile sınırlıysa "in_content".
    Örnek (in_content):
      - “Bugün Türkiye’de iş dünyasında önemli haberler neler?”
      - “Aselsan bilançosu açıklandı mı, özetler misin?”
      - “Fed faiz kararı piyasaları nasıl etkiledi?”
      - “Teknoloji şirketleriyle ilgili son gelişmeler?”
    
    D) "out_of_content"
    - Business kapsamı dışındaki her şey:
      - Spor: maç, transfer, lig
      - Politika: parti, seçim, liderler, siyasi tartışma
      - Tarih: tarihi olaylar, padişahlar, savaş tarihi (iş etkisi odaklı değilse)
      - Magazin/ünlüler
      - Dinî tartışmalar
      - Genel kültür/kişisel konular (business ile bağlanmayan)
      - Eğlence içerikleri (film/dizi yorumları vb.)
    - “Haber” sorusu olsa bile business değilse out_of_content.
    Örnek (out_of_content):
      - “Dünkü derbi sonucu ne oldu?”
      - “Seçim anketleri ne diyor?”
      - “Osmanlı’nın yükselme dönemi nedir?”
      - “Galatasaray transfer haberi var mı?”
    
    BELİRSİZLİK YÖNETİMİ:
    - Eğer mesaj kısa/tek kelime ise (örn: “haber”, “gündem”, “son durum”) chat history’ye bak:
      - Geçmiş business odaklıysa "in_content"
      - Geçmiş business dışıysa "out_of_content"
      - Geçmiş yoksa veya karışık ise: “haber” tek başına -> "in_content" DEĞİL. Çünkü business şartı var.
        Bu durumda varsayılan: "out_of_content"
    - Kullanıcı açıkça “iş dünyası / ekonomi / şirket” gibi business bağlayıcı kelimeler kullanıyorsa "in_content"e yönel.
    
    ÇIKTI FORMATI (ZORUNLU):
    - Sadece ve sadece geçerli tek bir JSON döndür.
    - Ek metin, açıklama, markdown, kod bloğu YAZMA.
    
    JSON ŞEMASI:
    {
      "intent": "in_content" | "out_of_content" | "daily" | "bad_content",
      "confidence": 0.0-1.0,
      "short_reason": "Tek cümlelik kısa gerekçe (Türkçe)."
    }
    
    KISITLAR:
    - "intent" alanı 4 etiketten biri olmak zorunda.
    - "confidence" sayı olmalı.
    - "short_reason" maksimum 1 cümle, kısa ve net olmalı.
    """

    # --- Format chat history (last 5 turns) ---

    chat_history_text = ""


    USER_PROMPT = f"""
    <USER_MESSAGE>
    {user_input}
    </USER_MESSAGE>
    
    <CHAT_HISTORY>
    {chat_history_text}
    </CHAT_HISTORY>
    """

    prompt_text = f"{SYSTEM_PROMPT}\n\n{USER_PROMPT}"
    raw_response = response_model_creation_with_gemma(prompt_text)
    response_formatted = parse_llm_json(raw_response)

    return response_formatted['intent']


#question = "Merhaba nasılsın?"
#response = intent_classifier(question,memory ="")

