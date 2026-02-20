from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model files
model = pickle.load(open("rainfall.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
imputer = pickle.load(open("imputer.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    print(request.form)
    features = [
        float(request.form['temp']),
        float(request.form['humidity']),
        float(request.form['wind']),
        float(request.form['pressure']),
        float(request.form['cloud'])
    ]

    final_features = np.array([features])

    final_features = imputer.transform(final_features)
    final_features = scaler.transform(final_features)

    prediction = model.predict(final_features)

    if prediction[0] == 1:
        return render_template("chance.html")
    else:
        return render_template("noChance.html")

if __name__ == "__main__":
    app.run(debug=True)

