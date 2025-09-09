# rules.py
# A tiny, interpretable rule system that combines image prediction + text symptom input

RULES = [
    # (condition_fn, decision_text, weight)
    (lambda img, sym: img=='powdery_mildew' and 'white powder' in sym.lower(), 'Likely Powdery Mildew (fungal). Consider fungicide spray and improved airflow.', 0.9),
    (lambda img, sym: img=='rust' and 'orange' in sym.lower(), 'Likely Rust disease. Remove infected leaves and use appropriate fungicide.', 0.85),
    (lambda img, sym: img=='leaf_blight' and 'brown spots' in sym.lower(), 'Likely Leaf Blight. Ensure good drainage and remove infected tissue.', 0.85),
]

def apply_rules(image_pred, symptom_text):
    votes = []
    image_label = image_pred.get('prediction')
    for cond, text, w in RULES:
        try:
            if cond(image_label, symptom_text or ''):
                votes.append({'text': text, 'weight': w})
        except Exception:
            continue
    return votes
