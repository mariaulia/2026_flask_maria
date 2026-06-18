from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Membuka file model dan scaler
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

model_names = ['Decision Tree', 'SVC']

@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    selected_model = request.form['model']
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree']),
        'Age': int(request.form['age'])
    }
    
    input_data = pd.DataFrame(data, index=[0])
    input_data_scaled = scaler.transform(input_data)
    
    # Get the selected model based on the user's choice
    selected_model_idx = model_names.index(selected_model)
    selected_model_obj = model[selected_model_idx]
    
    print(input_data)
    input_data = scaler.transform(input_data) # Transform the training and test sets
    print(input_data)
    
    # Make the prediction using the selected model
    prediction = selected_model_obj.predict(input_data_scaled)
    print(prediction)
    
    if prediction == 1:
        prediction = 'Diabetic'
    else:
        prediction = 'Non-Diabetic'
        
    return render_template("index.html", model_names=model_names, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)