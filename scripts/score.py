import json
import os
import pandas as pd
import joblib

def init():
    global model
    model_path = os.path.join(os.getenv("AZUREML_MODEL_DIR"), "model_output")
    model_pkl_path = os.path.join(model_path, "model.pkl")
    print(f"Loading MLflow model from: {model_path}")
    print(f"Contents: {os.listdir(os.path.join(os.getenv('AZUREML_MODEL_DIR')))}")
    
    model = joblib.load(model_pkl_path)
    print("✅ MLflow model loaded!")

def run(raw_data):
    data = json.loads(raw_data)['data']
    df = pd.DataFrame(data)
    predictions = model.predict(df)
    return json.dumps({"predictions by iris model": predictions.tolist()})
