import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv("Carbon Emission.csv")

# Preprocessing
categorical_columns = data.select_dtypes(include=['object']).columns
label_encoder = LabelEncoder()
for col in categorical_columns:
    data[col] = label_encoder.fit_transform(data[col])

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

scaler = StandardScaler()
X = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
model = LinearRegression()
model.fit(X_train, y_train)


st.title("🌍 Carbon Footprint Prediction App")

st.write("Enter your details to estimate your carbon footprint:")


input_data = []
for i, col in enumerate(data.columns[:-1]):
    value = st.number_input(f"Enter value for {col}", value=float(data[col].mean()))
    input_data.append(value)

if st.button("Predict"):
    input_array = np.array(input_data).reshape(1, -1)
    input_array = scaler.transform(input_array)
    
    prediction = model.predict(input_array)[0]

    st.success(f"✅ Estimated Carbon Footprint: {prediction:.2f} units")

   
    st.subheader("💡 Personalized Suggestions")
    
    if np.isnan(prediction):
        st.error("Prediction failed — check input values.")
    else:
        if prediction > 5000:
            st.warning(
                "⚠️ Your footprint is very high! Consider:\n\n"
                "- Switching to renewable energy (solar/wind)\n"
                "- Reducing car travel and using public transport\n"
                "- Avoiding frequent air travel\n"
                "- Reducing high-carbon foods (red meat, dairy)"
            )
        elif prediction > 2000:
            st.info(
                "🙂 Your footprint is moderate. You can:\n\n"
                "- Use public transport or carpool\n"
                "- Introduce meat-free days\n"
                "- Improve home energy efficiency (LEDs, unplug devices)"
            )
        else:
            st.success(
                "🌿 Excellent! Your carbon footprint is low. Keep doing:\n\n"
                "- Energy-saving habits\n"
                "- Low-carbon food choices\n"
                "- Walking/biking when possible"
            )

    
    st.subheader("🌳 Carbon Offset Calculator")
    
    try:
        trees_needed = prediction / 22.0
        if trees_needed <= 0:
            st.write("Your footprint is zero or negative (unexpected) — no trees needed.")
        else:
            st.write(f"To offset your yearly footprint, you'd need to plant about **{trees_needed:.0f} trees**.")
        st.caption("Note: This is an approximate estimate (1 tree ≈ 22 kg CO₂/year).")
    except Exception as e:
        st.error("Could not calculate trees needed: " + str(e))
