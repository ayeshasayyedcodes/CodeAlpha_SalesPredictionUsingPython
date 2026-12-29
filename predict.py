import pandas as pd
import joblib

# Load saved model
model = joblib.load("sales_prediction_model.pkl")

print("===== SALES PREDICTION SYSTEM =====")

# Accept user input
tv = float(input("Enter TV advertising spend: "))
radio = float(input("Enter Radio advertising spend: "))
newspaper = float(input("Enter Newspaper advertising spend: "))

# Prepare input data
input_data = pd.DataFrame({
    "TV": [tv],
    "Radio": [radio],
    "Newspaper": [newspaper]
})

# Predict sales
prediction = model.predict(input_data)

print("\n===== PREDICTION RESULT =====")
print("TV Spend:", tv)
print("Radio Spend:", radio)
print("Newspaper Spend:", newspaper)

print("Predicted Sales:", round(prediction[0], 2))