from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    model = None
    print("❌ Error: model.pkl not found. Run train_model.py first.")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None

    if request.method == 'POST' and model:
        try:
            gender = 1 if request.form['gender'] == 'F' else 0
            studytime = int(request.form['studytime'])
            failures = int(request.form['failures'])
            absences = int(request.form['absences'])
            g1 = int(request.form['g1'])
            g2 = int(request.form['g2'])

            # Validate inputs
            if not (1 <= studytime <= 4 and 0 <= failures <= 10 and 0 <= absences <= 100 and 0 <= g1 <= 20 and 0 <= g2 <= 20):
                error = "Invalid input values! Use: Study Time (1-4), Failures (0-10), Absences (0-100), G1/G2 (0-20)."
            else:
                features = np.array([[gender, studytime, failures, absences, g1, g2]])
                prediction = model.predict(features)[0]
        except (ValueError, KeyError):
            error = "Please enter valid numbers!"

    return render_template('index.html', prediction=prediction, error=error, model_available=bool(model))

if __name__ == '__main__':
    app.run(debug=True)