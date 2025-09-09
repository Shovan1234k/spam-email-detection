from flask import Flask, render_template, request
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        message = request.form["message"]
        data = [message]
        vectorized = vectorizer.transform(data)
        prediction = model.predict(vectorized)[0]
        
        result = "Spam 🚫" if prediction == 1 else "Ham ✅"
        return render_template("index.html", prediction_text=f"Message is: {result}")

if __name__ == "__main__":
    app.run(debug=True)