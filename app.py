
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model/model.joblib")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        sweetness = float(request.form["sweetness"])
        sourness = float(request.form["sourness"])
        weight_g = float(request.form["weight_g"])

        if not (0 <= sweetness <= 10 and 0 <= sourness <= 10 and 1 <= weight_g <= 1000):
            return render_template(
                "index.html",
                error="Please enter valid values."
            )

        data = pd.DataFrame({
            "sweetness": [sweetness],
            "sourness": [sourness],
            "weight_g": [weight_g]
        })

        prediction = model.predict(data)[0]

        return render_template(
            "index.html",
            result=prediction
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid numeric values."
        )


if __name__ == "__main__":
    app.run(debug=True)
