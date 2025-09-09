# model.py
# Loads a TensorFlow MobileNetV2 model (optionally fine-tuned) for plant disease classification

import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2
import os

CLASS_NAMES = [
    'healthy',
    'powdery_mildew',
    'leaf_blight',
    'rust'
]

MODEL_PATH = 'models/mobilenet_plant.h5'


def load_image(img_bytes, target_size=(224,224)):
    from PIL import Image
    img = Image.open(img_bytes).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img)
    arr = preprocess_input(arr.astype('float32'))
    return np.expand_dims(arr, axis=0)

def load_model(force_rebuild=False):
    # If you have a fine-tuned model saved at MODEL_PATH, load it; otherwise load base MobileNetV2 with random head
    if os.path.exists(MODEL_PATH) and not force_rebuild:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model

    base = MobileNetV2(include_top=False, input_shape=(224,224,3), pooling='avg')
    x = base.output
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    preds = tf.keras.layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
    model = tf.keras.Model(inputs=base.input, outputs=preds)
    return model

def predict_from_pil(img_pil, model):
    # img_pil: file-like object or PIL image
    import io
    if hasattr(img_pil, 'read'):
        img_pil = img_pil
    arr = load_image(img_pil)
    probs = model.predict(arr)[0]
    top_idx = int(np.argmax(probs))
    return {
        'prediction': CLASS_NAMES[top_idx],
        'confidence': float(probs[top_idx]),
        'probabilities': {c: float(probs[i]) for i,c in enumerate(CLASS_NAMES)}
    }
