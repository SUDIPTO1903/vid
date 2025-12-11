# chatbot_hin_ben.py
from openai import OpenAI
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import os
import sys

# ---------- Config ----------
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-3.5-turbo"
CHUNK_SIZE = 200
TOP_K = 3

# ---------- Load OpenAI client ----------
api_key = os.getenv("OPENAI_API_KEY") or input("Enter OpenAI API key (sk-...): ").strip()
if not api_key:
    print("OpenAI API key required. Exiting.")
    sys.exit(1)
client = OpenAI(api_key=api_key)

# ---------- Load transcript ----------
transcript_path = Path("transcript.txt")
if not transcript_path.exists():
    print("transcript.txt not found. Run transcription step first.")
    sys.exit(1)
transcript_text = transcript_path.read_text(encoding="utf-8").strip()
if not transcript_text:
    print("transcript.txt is empty. Exiting.")
    sys.exit(1)

# ---------- Chunking ----------
def chunk_text(text, max_words=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i:i+max_words]))
    return chunks

chunks = chunk_text(transcript_text)

# ---------- Embeddings ----------
def embed_list(texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([d.embedding for d in resp.data])

print(f"Creating embeddings for {len(chunks)} chunks (this may cost API credits)...")
chunk_embeds = embed_list(chunks)

# ---------- Retrieval ----------
def retrieve_top_chunks(query, top_k=TOP_K):
    q_emb = embed_list([query])[0]
    sims = cosine_similarity([q_emb], chunk_embeds)[0]
    idxs = sims.argsort()[-top_k:][::-1]
    return [(idx, float(sims[idx]), chunks[idx]) for idx in idxs]

# ---------- Language settings ----------
LANG_CONFIG = {
    "hindi": {
        "code": "hi",
        "fallback": "मुझे इस बारे में जानकारी नहीं है।",
        "system_instr": "सहज, सरल और प्राकृतिक हिंदी में उत्तर दें। केवल दिए गए ट्रांसक्रिप्ट अंशों का उपयोग करें। अगर उत्तर अंशों में नहीं है तो केवल यही लिखें: \"मुझे इस बारे में जानकारी नहीं है।\""
    },
    "bengali": {
        "code": "bn",
        "fallback": "আমি এই বিষয়ে কিছু জানি না।",
        "system_instr": "সহজ, পরিষ্কার এবং স্বাভাবিক বাংলায় উত্তর দিন। কেবল প্রদত্ত ট্রান্সক্রিপ্ট অংশগুলির উপর ভিত্তি করে উত্তর দিন। যদি উত্তর না থাকে, তাহলে কেবল লিখুন: \"আমি এই বিষয়ে কিছু জানি না।\""
    }
}

def choose_initial_language():
    print("Choose language / ভাষা নির্বাচন করুন: [hindi / bengali]")
    while True:
        c = input("Language: ").strip().lower()
        if c in LANG_CONFIG:
            return c
        print("Invalid. Type 'hindi' or 'bengali'.")

# ---------- Chat loop ----------
print("\n--- Multilingual RAG Chatbot ---")
lang = choose_initial_language()
print(f"Conversation language set to: {lang}\n")
print("Commands:")
print("  /lang hindi     -> switch to Hindi")
print("  /lang bengali   -> switch to Bengali")
print("  exit            -> quit\n")

while True:
    user = input("You: ").strip()
    if not user:
        continue

    # handle commands
    if user.lower() in ("exit", "quit", "bye"):
        bye = {"hindi":"बॉट: अलविदा!","bengali":"বট: বিদায়!"}[lang]
        print(bye)
        break
    if user.startswith("/lang "):
        new = user.split("/lang",1)[1].strip().lower()
        if new in LANG_CONFIG:
            lang = new
            print(f"Language switched to: {lang}")
            continue
        else:
            print("Unknown language. Use '/lang hindi' or '/lang bengali'.")
            continue

    # retrieval (we use the raw user query as-is; embeddings are multilingual)
    top = retrieve_top_chunks(user, top_k=TOP_K)
    context_text = "\n\n".join([f"[idx:{idx} score:{score:.3f}] {txt}" for idx, score, txt in top])

    # build messages
    system_msg = LANG_CONFIG[lang]["system_instr"]
    user_prompt = f"ट्रांसक्रिप्ट अंश / Transcript excerpts:\n\n{context_text}\n\nप्रश्न / Question: {user}\n\nकृपया उत्तर দিন।" if lang=="hindi" else f"ট্রান্সক্রিপ্ট অংশ:\n\n{context_text}\n\nপ্রশ্ন: {user}\n\nঅনুগ্রহ করে উত্তর দিন।"

    messages = [
        {"role":"system", "content": system_msg},
        {"role":"user", "content": user_prompt}
    ]

    try:
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=300
        )
        answer = resp.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Error calling API: {e}"

    # If model returns something unexpectedly in English "I don't know", normalize to fallback
    fallback = LANG_CONFIG[lang]["fallback"]
    # Normalize common english "I don't know" to the chosen language fallback
    lower_ans = answer.strip().lower()
    if any(phrase in lower_ans for phrase in ["i don't know","i do not know","i'm not sure","cannot answer"]):
        answer = fallback

    print(f"\nBot ({lang}): {answer}\n")
