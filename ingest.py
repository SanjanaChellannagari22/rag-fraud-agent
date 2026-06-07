from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle

model = SentenceTransformer("all-MiniLM-L6-v2")

def load_documents(docs_folder = "docs"):
    documents = []
    for filename in os.listdir(docs_folder):
        if filename.endswith(".txt"):
            with open(os.path.join(docs_folder, filename), "r") as f:
                text = f.read()
                documents.append({"filename": filename, "text": text})
    return documents

def chunk_documents(documents, chunk_size = 200):
    chunks = []
    for doc in documents:
        words = doc["text"].split()
        for i in range(0,len(words), chunk_size):
            chunk = " ".join(words[i:i+chunk_size])
            chunks.append({"filename": doc["filename"], "text": chunk})
    return chunks

def build_index(chunks):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, "vector_store.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"✅ Indexed {len(chunks)} chunks from {len(set(c['filename'] for c in chunks))} documents")

if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    build_index(chunks)