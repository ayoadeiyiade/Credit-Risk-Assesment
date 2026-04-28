import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import shap
import matplotlib.pyplot as plt
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from sklearn.preprocessing import LabelEncoder, StandardScaler
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(page_title="Credit Risk Assessment App", layout="wide")

# Title and description
st.title("Credit Risk Assessment App")
st.markdown("""
This application predicts the likelihood of a customer defaulting on a loan using a trained Random Forest model.
Enter the customer details below to receive a prediction and a visual explanation of the model's decision.
""")

# Initialize LabelEncoder
le = LabelEncoder()

# Define input feature groups
categorical_cols = ['employment_status', 'home_ownership']
numeric_cols = ['credit_score', 'annual_income', 'debt_to_income_ratio', 'loan_amount', 
                'loan_term_years', 'years_employed', 'number_of_open_accounts', 'past_due_payments', 
                'age']

# Load model and scaler
@st.cache_resource
def load_model_and_scaler(model_path='credit_model.pkl', scaler_path='scaler.pkl'):
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model/scaler: {e}")
        return None, None

# Preprocess data
def preprocess_data(new_data, scaler, model):
    try:
        data = new_data.copy()
        for col in categorical_cols:
            data[col] = le.fit_transform(data[col])
        data['debt_to_loan_ratio'] = data['debt_to_income_ratio'] / data['loan_amount']

        if hasattr(model, 'feature_names_in_'):
            expected_order = list(model.feature_names_in_)
        else:
            expected_order = numeric_cols + ['debt_to_loan_ratio'] + categorical_cols

        missing = [col for col in expected_order if col not in data.columns]
        if missing:
            st.error(f"Missing features: {missing}")
            return None

        numeric_to_scale = [col for col in expected_order if col in scaler.feature_names_in_]
        data[numeric_to_scale] = scaler.transform(data[numeric_to_scale])

        return data[expected_order]
    except Exception as e:
        st.error(f"Preprocessing error: {e}")
        return None

# Predict
def predict_new_data(new_data, model, scaler):
    processed_data = preprocess_data(new_data, scaler, model)
    if processed_data is None:
        return None, None, None
    try:
        prediction = model.predict(processed_data)
        probability = model.predict_proba(processed_data)[:, 1]
        return prediction[0], probability[0], processed_data
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None, None

# SHAP explanation
def generate_shap_explanation(model, processed_data):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(processed_data)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, processed_data, plot_type="bar", show=False)
        st.pyplot(plt)
        plt.close()
    except Exception as e:
        st.error(f"SHAP error: {e}")

# Email alert for high risk
def send_email_alert(to_email, risk_score):
    try:
        sender_email = "your_email@gmail.com"
        sender_password = "your_app_password"  # Use Gmail App Password here

        subject = "⚠️ High Credit Default Risk Alert"
        body = f"""
        Hello,

        This is an automated alert from the Credit Risk Assessment App.
        A customer's probability of default is {risk_score:.2%}, which is considered HIGH RISK.

        Please review this case urgently.

        Regards,
        Risk Engine Bot
        """

        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = to_email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, to_email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        st.warning(f"Email alert failed: {e}")
        return False

# Load model and scaler
model, scaler = load_model_and_scaler()
if model is None or scaler is None:
    st.stop()

# Input form
st.subheader("Enter Customer Details")
with st.form("customer_form"):
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.number_input("Credit Score (300-850)", 300, 850, 650)
        annual_income = st.number_input("Annual Income ($)", 20000, 150000, 60000)
        debt_to_income_ratio = st.number_input("Debt-to-Income Ratio", 0.1, 0.6, 0.3, format="%.3f")
        loan_amount = st.number_input("Loan Amount ($)", 5000, 50000, 25000)
        loan_term_years = st.selectbox("Loan Term (Years)", [3, 5, 7, 10], index=1)
    with col2:
        employment_status = st.selectbox("Employment Status", ['Employed', 'Self-Employed', 'Unemployed'])
        years_employed = st.number_input("Years Employed", 0, 30, 5)
        number_of_open_accounts = st.number_input("Number of Open Accounts", 1, 10, 3)
        past_due_payments = st.number_input("Past Due Payments", 0, 5, 0)
        home_ownership = st.selectbox("Home Ownership", ['Own', 'Rent', 'Mortgage'])
        age = st.number_input("Age", 18, 70, 35)

    email = st.text_input("Email (to receive high-risk alerts)", placeholder="user@example.com")
    submitted = st.form_submit_button("Predict")

# Handle submission
if submitted:
    new_customer = pd.DataFrame({
        'credit_score': [credit_score],
        'annual_income': [annual_income],
        'debt_to_income_ratio': [debt_to_income_ratio],
        'loan_amount': [loan_amount],
        'loan_term_years': [loan_term_years],
        'employment_status': [employment_status],
        'years_employed': [years_employed],
        'number_of_open_accounts': [number_of_open_accounts],
        'past_due_payments': [past_due_payments],
        'home_ownership': [home_ownership],
        'age': [age]
    })

    prediction, probability, processed_data = predict_new_data(new_customer, model, scaler)
    if prediction is not None:
        st.subheader("Prediction Result")
        st.write(f"**Prediction**: {'Default' if prediction == 1 else 'Non-Default'}")
        st.write(f"**Probability of Default**: {probability:.2%}")

        # Color-coded risk bar
        progress_percentage = int(probability * 100)
        bar_color = "green" if progress_percentage < 30 else "orange" if progress_percentage < 70 else "red"

        st.markdown("### Risk Level Bar")
        st.markdown(f"""
        <div style="background-color: lightgray; border-radius: 10px; width: 100%; height: 30px; position: relative;">
          <div style="width: {progress_percentage}%; background-color: {bar_color}; height: 100%; border-radius: 10px;"></div>
          <div style="position: absolute; width: 100%; text-align: center; top: 0; line-height: 30px; font-weight: bold;">
            {progress_percentage}%
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Gauge chart
        st.markdown("### Gauge Visualization")
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=progress_percentage,
            number={'suffix': "%"},
            delta={'reference': 50, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': bar_color},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "gold"},
                    {'range': [70, 100], 'color': "salmon"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': progress_percentage
                }
            },
            title={'text': "Default Risk (%)"}
        ))
        st.plotly_chart(fig, use_container_width=True)

        # SHAP Explanation
        st.subheader("Feature Importance (SHAP)")
        generate_shap_explanation(model, processed_data)

        # Email alert
        if progress_percentage >= 70 and email:
            sent = send_email_alert(email, probability)
            if sent:
                st.success(f"High-risk alert email sent to {email}")
            else:
                st.warning("Email not sent. Check credentials or internet connection.")
    else:
        st.error("Could not generate prediction. Check model or inputs.")

# Footer
st.markdown("---")
st.markdown(f"📁 Current Working Directory: `{os.getcwd()}`")
st.markdown("📌 Developed by Ayoade Iyiade — [ayoadeiyiade.com](https://ayoadeiyiade.com)")
