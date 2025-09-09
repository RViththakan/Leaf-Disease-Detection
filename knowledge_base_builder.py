# knowledge_base_builder.py
# Simple indexer for plain-text .txt files in a directory

import argparse
import os
from rag_retriever import build_index_from_texts

def load_text_files(kb_dir):
    texts = []
    metas = []
    for root, _, files in os.walk(kb_dir):
        for fname in files:
            if fname.lower().endswith(('.txt', '.md')):
                path = os.path.join(root, fname)
                with open(path, 'r', encoding='utf-8') as f:
                    texts.append(f.read())
                    metas.append({'path': path, 'title': fname})
    return texts, metas


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kb_dir', type=str, required=True)
    args = parser.parse_args()
    texts, metas = load_text_files(args.kb_dir)
    if not texts:
        print('No text files found in', args.kb_dir)
    else:
        build_index_from_texts(texts, metas)
        print('Indexed', len(texts), 'documents')
