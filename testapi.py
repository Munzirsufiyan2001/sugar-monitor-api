from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

print("Loading Model...")
model = joblib.load("sugar_model.pkl")
print("Model Loaded Successfully")

@app.route('/')
def home():
    return "API Working"

@app.route('/predict', methods=['POST'])
def predict():

    print("Request Received")
    print(request.json)

    try:
        data = request.json

        prediction = model.predict([[
            data["age"],
            data["before"],
            data["after"],
            data["before_dinner"],
            data["exercise"],
            data["diabetes"],
            data["sleep_hours"],
            data["medicine_taken"]
        ]])

        print("Prediction:", prediction[0])

        return jsonify({
            "result": str(prediction[0])
        })

    except Exception as e:
        print("ERROR:", e)

        return jsonify({
            "error": str(e)
        }), 500

if __name__ == '__main__':
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )