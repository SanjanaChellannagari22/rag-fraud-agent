import faiss
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index and chunks from disk
index = faiss.read_index("vector_store.index")
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

def search(query, top_k=3):
    # Convert question to vector
    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")

    # Search FAISS for most similar chunks
    distances, indices = index.search(query_vector, top_k)

    results = []
    for i in indices[0]:
        if i != -1:
            results.append(chunks[i]["text"])
    return results

def ask(question):
    # Step 1: find relevant chunks
    relevant_chunks = search(question)

    # Step 2: build context from chunks
    context = "\n\n".join(relevant_chunks)

    # Step 3: send to Groq with context
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Answer questions using ONLY the context provided. If the answer is not in the context, say 'I don't have that information.'"},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content

# Chat loop
while True:
    question = input("\nYou: ")
    if question.lower() == "quit":
        print("Goodbye!")
        break
    answer = ask(question)
    print(f"\nAria: {answer}")