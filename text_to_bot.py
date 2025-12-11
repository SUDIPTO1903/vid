from openai import OpenAI
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

client = OpenAI(api_key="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")

# ------------------ 1. PASTE YOUR TRANSCRIPT HERE ------------------
transcript_text = """
This is Mr. B's world on candy where every week we review one of my favorite candies But also special things that you never thought you could use candy for So with this week we're gonna be focusing on One of my favorite all-times candies chocolate bars when it's really not chocolate bars just chocolate is Reese's Pieces Pieces so yes, obviously this is awesome It's just awesomeness, and it's the peanut butter and chocolate But you are gonna learn three things that you can do with your Reese's Pieces Number one you can use it as a coaster I Really care about protecting my table number two Of course you can wear it This is like they're gonna be the new trend you guys need to start this now They've been proven that by the year 2022 all jewelry will really be candy based. That's scientific fact Read up on it and one final thing you can do with your candy is it may save your life Who's in my chair Candy protects Kills your teeth protects your life That's that should be like the new slogan for like Hershey's or something just kills your teeth protects your life And finally after you have used your candy to protect your table Worn it as the best accessory and saved your life obviously You can't eat it, and this is the best way to have your candy after it's just it's rescued your life, man It just tastes better you taste You taste the the salvation in it, and it's like saving grace. Oh, yeah Only way to get it alright guys So that's all we have for this week tune in to next week when we will be going over tic-tacs Tic-tacs do they freshen your breath or terrorize the government you'll be the judge
"""

# ------------------ 2. CHUNK THE TEXT ------------------
def chunk_text(text, max_words=200):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i + max_words])
        chunks.append(chunk)
    return chunks

chunks = chunk_text(transcript_text)

# ------------------ 3. GET EMBEDDINGS FOR EACH CHUNK ------------------
def embed(text_list):
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text_list
    )
    return np.array([x.embedding for x in resp.data])

chunk_embeddings = embed(chunks)

# ------------------ 4. RETRIEVAL FUNCTION ------------------
def retrieve_relevant_chunks(query, top_k=3):
    q_emb = embed([query])[0]
    sims = cosine_similarity([q_emb], chunk_embeddings)[0]
    idxs = sims.argsort()[-top_k:][::-1]
    return [(chunks[i], sims[i]) for i in idxs]

# ------------------ 5. CHATBOT LOOP ------------------
print("\n📌 Chatbot ready! Ask anything based on the transcript.\nType 'exit' to quit.\n")

while True:
    user_q = input("You: ")

    if user_q.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break

    # 1. retrieve context
    top_chunks = retrieve_relevant_chunks(user_q)

    context_text = "\n\n".join([f"[{round(score,3)}] {chunk}" for chunk, score in top_chunks])

    # 2. ask model
    prompt = f"""
You are an assistant who answers ONLY using the transcript below.
If the answer is not present, say "I don't know".

Transcript Context:
{context_text}

Question: {user_q}

Answer:
"""

    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role":"user","content": prompt}],
        max_tokens=250
    )

    print("\nBot:", resp.choices[0].message.content, "\n")
