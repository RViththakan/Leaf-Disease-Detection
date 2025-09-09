# app_streamlit.py
import streamlit as st
from model import load_model, predict_from_pil
from rag_retriever import query_index
from knowledge_base_builder import load_text_files
from rules import apply_rules
from utils import read_imagefile
from explain_prediction import explain_prediction
import os

st.set_page_config(page_title='Plant Doctor', layout='centered')
st.title('🌿 Plant Doctor — Automated Plant Disease Diagnosis')

# Sidebar
with st.sidebar:
    st.header('About')
    st.write('Upload a leaf image or describe symptoms. The system combines image classification, RAG retrieval from the knowledge base, and simple rules.')
    if st.button('Index sample KB'):
        if os.path.exists('kb_sample'):
            from knowledge_base_builder import build_index_from_texts
            texts, metas = load_text_files('kb_sample')
            build_index_from_texts(texts, metas)
            st.success('Sample KB indexed')
        else:
            st.warning('No sample KB found (create folder kb_sample with .txt files).')

# Inputs
uploaded = st.file_uploader('Upload leaf image (jpg/png)', type=['jpg','jpeg','png'])
symptoms = st.text_input('Describe symptoms (optional):')

# Load model
model = load_model()

if st.button('Diagnose'):
    if not uploaded and not symptoms:
        st.warning('Provide an image or describe symptoms to run diagnosis.')
    else:
        with st.spinner('Running diagnosis...'):
            # ========================
            # 1. Image Prediction
            # ========================
            image_result = None
            if uploaded:
                img_bytes = read_imagefile(uploaded)
                image_result = predict_from_pil(img_bytes, model)
            else:
                image_result = {'prediction': 'unknown', 'confidence': 0.0}

            st.subheader('Image Model Prediction')
            st.write(image_result)

            # ========================
            # 2. Rule-based & Explanation Columns
            # ========================
            col1, col2 = st.columns(2)

            # Column 1: Rule-based suggestions
            with col1:
                st.subheader('Rule-based Checks')
                rules = apply_rules(image_result, symptoms)
                if rules:
                    for r in rules:
                        st.markdown(f"- **{r['text']}** (weight {r['weight']})")
                else:
                    st.write('No rule matched.')

            # Column 2: ChatGPT explanation
            with col2:
                st.subheader('AI Explanation')
                try:
                    explanation = explain_prediction(image_result, plant_name="your plant")
                    st.markdown(explanation)
                except Exception as e:
                    st.error(f"Failed to generate explanation: {e}")

            # ========================
            # 3. Knowledge Base Lookup (full width)
            # ========================
            st.subheader('Knowledge Base Lookup')
            if symptoms:
                kb_results = query_index(symptoms, k=3)
                if kb_results:
                    for i, r in enumerate(kb_results):
                        st.markdown(f"**Result {i+1}** (score {r['score']:.4f})\n\n{r['text'][:500]}...")
                else:
                    st.write('No KB results — index documents first using the sidebar or run knowledge_base_builder.')

            st.success('Diagnosis Complete')
