# Automated Plant Disease Diagnosis (Expert System)

Quick-start:
1. Create a Python venv and install requirements: `pip install -r requirements.txt`
2. Prepare a knowledge base folder `kb/` with text documents (PDFs or .txt) describing diseases and treatments. Run `python knowledge_base_builder.py --kb_dir kb/` to index.
3. Start the app: `streamlit run app_streamlit.py` and open the provided URL.

Files:
- app_streamlit.py : Streamlit frontend + simple orchestration
- model.py : Image model loader + inference helper
- rag_retriever.py : Builds/queries a FAISS vector store using sentence-transformers
- knowledge_base_builder.py : Indexes plain-text files in a folder
- rules.py : Small rule-based expert layer that fuses image + symptom
- utils.py : Helper functions

Notes:
- This repository uses a pre-trained MobileNetV2 from TensorFlow for image classification and a sentence-transformers model for retrieval.
- You do not need to fully train a model to test inference. The code contains checkpoints to use a lightweight demo dataset or random predictions for quick testing.
