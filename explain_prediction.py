# explain_prediction.py
import os
from dotenv import load_dotenv
import openai

# Load environment variables from .env file
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY

def explain_prediction(prediction_dict, plant_name="the plant"):
    """
    Sends model prediction to ChatGPT and returns a human-readable explanation.
    
    prediction_dict: {
        'prediction': 'powdery_mildew',
        'confidence': 0.85,
        'probabilities': {'healthy':0.05, 'powdery_mildew':0.85, 'leaf_blight':0.07, 'rust':0.03}
    }
    """
    
    prediction = prediction_dict.get('prediction', 'unknown')
    confidence = prediction_dict.get('confidence', 0.0)
    probabilities = prediction_dict.get('probabilities', {})
    
    prompt = f"""
A leaf image from {plant_name} was analyzed by a plant disease model.
Prediction: {prediction}
Confidence: {confidence:.2f}
Class probabilities: {probabilities}

Please explain this prediction in simple terms for a gardener. Include:
- What the disease is (if applicable)
- How confident the model is
- Practical actions or remedies to treat or prevent it
- Any additional tips for plant care
"""
    
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        explanation = response['choices'][0]['message']['content']
        return explanation
    except Exception as e:
        return f"Error generating explanation: {e}"
