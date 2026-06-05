from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("sugar_model.pkl")

@app.route("/")
def home():
    return "Sugar Monitoring AI API Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    input_data = pd.DataFrame([[
        data["age"],
        data["before"],
        data["after"],
        data["before_dinner"],
        data["exercise"],
        data["diabetes"],
        data["sleep_hours"],
        data["medicine_taken"]
    ]], columns=[
        "age",
        "before",
        "after",
        "before_dinner",
        "exercise",
        "diabetes",
        "sleep_hours",
        "medicine_taken"
    ])

    prediction = int(model.predict(input_data)[0])

    if prediction == 0:
        result = "Low Risk"
    elif prediction == 1:
        result = "Normal Risk"
    else:
        result = "High Risk"

    return jsonify({
        "prediction": result
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)