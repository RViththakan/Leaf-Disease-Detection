# rag_retriever.py
# Build a FAISS vectorstore over plain-text disease docs and query it with an embedding model

from sentence_transformers import SentenceTransformer
import os
import faiss
import numpy as np
import pickle

INDEX_PATH = 'kb/index.faiss'
META_PATH = 'kb/meta.pkl'
EMB_MODEL = 'all-MiniLM-L6-v2'

def build_index_from_texts(texts, metadatas=None):
    model = SentenceTransformer(EMB_MODEL)
    embs = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embs)
    os.makedirs('kb', exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, 'wb') as f:
        pickle.dump({'texts': texts, 'meta': metadatas}, f)
    return index

def load_index():
    if not os.path.exists(INDEX_PATH):
        return None
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, 'rb') as f:
        meta = pickle.load(f)
    return index, meta

def query_index(question, k=3):
    model = SentenceTransformer(EMB_MODEL)
    emb = model.encode([question], convert_to_numpy=True)
    idx_meta = load_index()
    if idx_meta is None:
        return []
    index, meta = idx_meta
    D, I = index.search(emb, k)
    results = []
    for score, i in zip(D[0], I[0]):
        results.append({'score': float(score), 'text': meta['texts'][i], 'meta': None if not meta.get('meta') else meta['meta'][i]})
    return results
