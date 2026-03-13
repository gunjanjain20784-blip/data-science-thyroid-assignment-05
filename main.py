from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("thyroid_model_joblib")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/predict")
def project():
    return render_template("project.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    tsh = float(request.form["tsh"])
    t3 = float(request.form["t3"])
    tt4 = float(request.form["tt4"])

    data = np.array([[age, tsh, t3, tt4]])

    prediction = model.predict(data)

    return render_template("project.html", prediction=prediction[0])


if __name__ == "__main__":
    app.run(debug=True)