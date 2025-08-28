from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import joblib
import json

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load("nutrition_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load diet plans from JSON
with open("diet_plan.json", "r") as file:
    diet_plans = json.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get the uploaded file
        file = request.files["file"]
        category = request.form.get("category")

        # Check if a file was uploaded
        if not file:
            return jsonify({"error": "No file uploaded"}), 400

        # Read the CSV file into a dataframe
        df = pd.read_csv(file)

        # Check for required columns
        required_columns = ["Gene_A", "Gene_B", "Gene_C", "Gene_D", "Gene_E"]
        if not all(col in df.columns for col in required_columns):
            return jsonify({"error": "CSV file format incorrect. Missing required columns."}), 400

        # Scale the input data
        X_scaled = scaler.transform(df[required_columns])

        # Predict nutrition score
        nutrition_score = model.predict(X_scaled).mean()

        # Get the diet plan based on user selection
        diet_plan = diet_plans.get(category, "No diet plan available for the selected category.")

        return jsonify({
            "nutrition_score": nutrition_score,
            "diet_plan": diet_plan
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
