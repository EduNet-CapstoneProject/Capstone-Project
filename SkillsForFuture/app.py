from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import pickle

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('minmaxscaler.pkl', 'rb'))
label_map = pickle.load(open('label_map.pkl', 'rb'))

# Load dataset for ideal value lookup
df = pd.read_csv('crop_data.csv')

app = Flask(__name__)

# Input format validation
def is_valid_input(n, p, k, temperature, humidity, ph, rainfall):
    return not any([
        n < 5, p < 5, k < 5,
        temperature < 5 or temperature > 50,
        humidity < 10 or humidity > 100,
        ph < 3 or ph > 10,
        rainfall < 10
    ])

# Atemperaturegricultural reasonability validation
def is_reasonable_input(n, p, k,temperature , humidity, ph, rainfall):
    return all([
        20 <= n <= 140,
        20 <= p <= 140,
        20 <= k <= 200,
        15 <= temperature <= 45,
        40 <= humidity <= 100,
        4.5 <= ph <= 8.5,
        50 <= rainfall <= 300
    ])

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract inputs
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # Basic check
        if not is_valid_input(N, P, K, temperature, humidity, ph, rainfall):
            result = "⚠️ Please enter valid numeric values in acceptable format. Some entries are too extreme to process."
            return render_template("index.html", result=result)

        # Realistic agricultural range check
        if not is_reasonable_input(N, P, K, temperature, humidity, ph, rainfall):
            result = "⚠️ The values you entered are too extreme or unrealistic for any viable crop. Please adjust them within realistic agricultural ranges."
            return render_template("index.html", result=result)

        # Prediction
        features = [N, P, K, temperature, humidity, ph, rainfall]
        scaled = scaler.transform([features])
        pred = model.predict(scaled)[0]
        crop = label_map.get(pred, "Unknown")

        # Get ideal mid-ranges for predicted crop
        crop_name = crop.lower()
        crop_data = df[df['label'].str.lower() == crop_name]
        ideal_means = crop_data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].mean().round(2).tolist()

        result = f"🌾 {crop.capitalize()} is the best crop to be cultivated right there."

        return render_template(
            "index.html",
            result=result,
            inputs=features,
            ideal=ideal_means
        )

    except Exception as e:
        return render_template("index.html", result=f"❌ Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
