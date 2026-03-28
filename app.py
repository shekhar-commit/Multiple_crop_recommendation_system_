from flask import Flask, render_template, request
import pandas as pd
import pickle
import json
import numpy as np

app = Flask(__name__)

# ---------------- LOAD MODELS ----------------
encoder = pickle.load(open("models/encoder.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))
model_gbc = pickle.load(open("models/model_gbc.pkl", "rb"))

# ---------------- LOAD JSON DATA ----------------
with open("crop_agriculture_data.json", "r", encoding="utf-8") as f:
    crop_data = json.load(f)

with open("crop_data.json", "r", encoding="utf-8") as f:
    profit_data = json.load(f)


# ---------------- PREDICT TOP 3 CROPS ----------------
def predict_crop(N, P, K, temperature, humidity, ph, rainfall):

    input_df = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    )

    input_scaled = scaler.transform(input_df)

    probs = model_gbc.predict_proba(input_scaled)[0]
    probs = np.array(probs)

    top3 = probs.argsort()[-3:][::-1]

    crops = encoder.inverse_transform(top3)

    return [str(c).lower() for c in crops]


# ---------------- CALCULATE PROFIT ----------------
def calculate_profit(crop):
    
    data = profit_data[crop]

    revenue = data["yield"] * data["price"]
    profit = revenue - data["min_cost"]

    return {
        "cost": data["min_cost"],
        "yield": data["yield"],
        "price": data["price"],
        "risk": data["risk"],
        "season_type": data.get("season_type", "N/A"),
        "sowing_month": data.get("sowing_month", "N/A"),
        "harvesting_month": data.get("harvesting_month", "N/A"),
        "revenue": revenue,
        "profit": profit
    }


# ---------------- HOME PAGE ----------------
@app.route('/')
def home():
    return render_template("index.html")


# ---------------- PREDICT ROUTE ----------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])

        min_temperature = float(request.form['min_temperature'])
        max_temperature = float(request.form['max_temperature'])

        min_humidity = float(request.form['min_humidity'])
        max_humidity = float(request.form['max_humidity'])

        ph = float(request.form['ph'])

        min_rainfall = float(request.form['min_rainfall'])
        max_rainfall = float(request.form['max_rainfall'])

        # -------- VALIDATION --------
        if min_temperature > max_temperature:
            return "Error: Minimum Temperature cannot be greater than Maximum Temperature"

        if min_humidity > max_humidity:
            return "Error: Minimum Humidity cannot be greater than Maximum Humidity"

        if min_rainfall > max_rainfall:
            return "Error: Minimum Rainfall cannot be greater than Maximum Rainfall"

        # -------- TAKE AVERAGE FOR MODEL --------
        temperature = (min_temperature + max_temperature) / 2
        humidity = (min_humidity + max_humidity) / 2
        rainfall = (min_rainfall + max_rainfall) / 2

        # -------- GET TOP 3 CROPS --------
        crops = predict_crop(N, P, K, temperature, humidity, ph, rainfall)

        crop_details = {}

        for crop in crops:
            if crop in profit_data:
                crop_details[crop] = calculate_profit(crop)

        return render_template(
            "select_crop.html",
            crops=crops,
            crop_details=crop_details
        )

    except Exception as e:
        return f"Prediction Error: {str(e)}"


# ---------------- CROP DETAIL PAGE ----------------
@app.route('/crop_detail', methods=['POST'])
def crop_detail():
    crop = request.form['crop'].lower()
    details = crop_data.get(crop)

    return render_template("crop_detail.html", crop=crop, details=details)


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)