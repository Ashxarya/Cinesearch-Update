# load_pickle.py
import pickle

# Load your NLP model
with open("nlp_model.pkl", "rb") as f:
    model = pickle.load(f)

# Check the type safely
print("Model type:", type(model))

# Example: make a prediction
# Replace this with a sample feature vector that matches your model's input
X_sample = [[1, 0, 3, 5]]  # adjust to your features
prediction = model.predict(X_sample)
print("Sample prediction:", prediction)

# Optional: get prediction probabilities if supported
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(X_sample)
    print("Prediction probabilities:", probs)