import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
import uuid
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =============================
# Load ML model
# =============================
@st.cache_resource
def load_model():
    try:
        with open("models/diabetes_model.pkl", "rb") as model_file:
            model = pickle.load(model_file)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

def make_prediction(model, input_data):
    input_df = pd.DataFrame([input_data])
    return model.predict(input_df)[0]

# =============================
# Authentication (Local CSV)
# =============================
USERS_FILE = "users.csv"

def load_users():
    if os.path.exists(USERS_FILE):
        return pd.read_csv(USERS_FILE)
    return pd.DataFrame(columns=["username", "password"])

def save_user(username, password):
    users = load_users()
    if username in users["username"].values:
        return False
    new_user = pd.DataFrame([[username, password]], columns=["username", "password"])
    users = pd.concat([users, new_user], ignore_index=True)
    users.to_csv(USERS_FILE, index=False)
    return True

def check_login(username, password):
    users = load_users()
    user = users[(users["username"] == username) & (users["password"] == password)]
    return not user.empty

def ensure_default_user():
    if not os.path.exists(USERS_FILE):
        save_user("admin", "1234")

# =============================
# Prediction History
# =============================
HISTORY_FILE = "history.csv"

def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=["id", "timestamp", "username", "prediction", "data_type", "input_data"])

def save_history(username, prediction, data_type, input_data):
    history = load_history()
    record = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "username": username,
        "prediction": "Positive" if prediction == 1 else "Negative",
        "data_type": data_type,
        "input_data": str(input_data)
    }
    history = pd.concat([history, pd.DataFrame([record])], ignore_index=True)
    history.to_csv(HISTORY_FILE, index=False)

# =============================
# Pages
# =============================
def login_page():
    st.title(" Login / Sign Up")

    choice = st.radio("Choose", ["Login", "Sign Up"])
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if choice == "Login":
        if st.button("Login"):
            if check_login(username, password):
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.session_state["login_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid username or password")
    else:
        if st.button("Sign Up"):
            if save_user(username, password):
                st.success("User created! Please login now.")
            else:
                st.error("Username already exists.")

# =============================
# Dashboard Page
# =============================
def dashboard_page():
    st.title("WELCOME TO DASHBOARD")
    history = load_history()
    user_history = history[history["username"] == st.session_state["username"]]

    if user_history.empty:
        st.info("No history found. Make predictions to see dashboard stats.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            pos = (user_history["prediction"] == "Positive").sum()
            st.metric("Positive Predictions", pos)
        with col2:
            neg = (user_history["prediction"] == "Negative").sum()
            st.metric("Negative Predictions", neg)

        # 📈 Bar chart for predictions
        st.subheader("Prediction Distribution")
        fig, ax = plt.subplots()
        ax.bar(["Positive", "Negative"], [pos, neg], color=["#2ecc71", "#e74c3c"])
        ax.set_ylabel("Count")
        ax.set_title("Positive vs Negative Predictions")
        st.pyplot(fig)

        # 🕒 Recent History
        st.subheader("Recent History")
        st.dataframe(user_history.tail(10))

        # 📥 Download Button
        csv = user_history.to_csv(index=False)
        st.download_button(
            label=" Download Your Prediction History",
            data=csv,
            file_name=f"{st.session_state['username']}_history.csv",
            mime="text/csv"
        )

# =============================
# Upload & Train Page
# =============================
def upload_dataset_page():
    st.title("📂 Upload & Train Model")

    uploaded_file = st.file_uploader("Upload CSV file (must include 'Outcome' column)", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("Dataset Preview")
        st.write(df.head())

        if "Outcome" not in df.columns:
            st.error("❌ Dataset must contain 'Outcome' column (0 = Negative, 1 = Positive)")
            return

        # Split data
        X = df.drop("Outcome", axis=1)
        y = df["Outcome"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if st.button("Train Model"):
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)

            os.makedirs("models", exist_ok=True)
            with open("models/custom_model.pkl", "wb") as f:
                pickle.dump(model, f)

            st.success("✅ Model trained and saved as 'models/custom_model.pkl'")

            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            st.metric("Model Accuracy", f"{acc*100:.2f}%")

            st.subheader("Classification Report")
            st.text(classification_report(y_test, y_pred))

            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Negative", "Positive"],
                        yticklabels=["Negative", "Positive"], ax=ax)
            st.pyplot(fig)

        # Predict with new data
        st.subheader(" Predict using this trained model")
        input_data = {}
        for col in X.columns:
            val = st.number_input(f"{col}", value=float(df[col].mean()))
            input_data[col] = val

        if st.button("Predict with Custom Model"):
            try:
                with open("models/custom_model.pkl", "rb") as f:
                    custom_model = pickle.load(f)
                pred = custom_model.predict(pd.DataFrame([input_data]))[0]
                if pred == 1:
                    st.error("The model predicts: Diabetes Positive")
                else:
                    st.success("The model predicts: Diabetes Negative")
                save_history(st.session_state["username"], pred, "custom", input_data)
            except Exception as e:
                st.error(f"Error using trained model: {e}")

# =============================
# Other Pages (Prediction / Real-Time / Batch / History)
# =============================
def prediction_page(model):
    st.title("🧮 Manual Prediction")
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=17, value=1)
        glucose = st.number_input("Glucose", min_value=0, max_value=200, value=100)
        blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=122, value=70)
        skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=99, value=20)
    with col2:
        insulin = st.number_input("Insulin", min_value=0, max_value=846, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=67.1, value=25.0, step=0.1)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.078, max_value=2.42, value=0.5, step=0.01)
        age = st.number_input("Age", min_value=1, max_value=120, value=30)

    input_data = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }

    if st.button("Predict"):
        prediction = make_prediction(model, input_data)
        if prediction == 1:
            st.error("The model predicts: Diabetes Positive")
        else:
            st.success("The model predicts: Diabetes Negative")
        save_history(st.session_state["username"], prediction, "manual", input_data)

def realtime_page(model):
    st.title("⚡ Real-time Prediction")
    if st.button("Generate & Predict New Data", use_container_width=True):
        new_data = {
            "Pregnancies": np.random.randint(0, 10),
            "Glucose": np.random.randint(80, 190),
            "BloodPressure": np.random.randint(60, 100),
            "SkinThickness": np.random.randint(10, 50),
            "Insulin": np.random.randint(0, 500),
            "BMI": round(np.random.uniform(20.0, 45.0), 1),
            "DiabetesPedigreeFunction": round(np.random.uniform(0.1, 1.5), 3),
            "Age": np.random.randint(20, 70),
        }

        st.subheader("Generated Patient Data")
        st.table(pd.DataFrame([new_data]))

        prediction = make_prediction(model, new_data)
        if prediction == 1:
            st.error("The model predicts: Diabetes Positive")
        else:
            st.success("The model predicts: Diabetes Negative")

        save_history(st.session_state["username"], prediction, "real-time", new_data)

def batch_prediction_page(model):
    st.title(" Batch Prediction from CSV")
    uploaded_file = st.file_uploader("Upload CSV file for prediction", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Data Preview")
        st.write(df.head())

        try:
            preds = model.predict(df)
            df["Prediction"] = ["Positive" if p == 1 else "Negative" for p in preds]
            st.subheader(" Prediction Results")
            st.dataframe(df)

            for _, row in df.iterrows():
                save_history(
                    st.session_state["username"],
                    1 if row["Prediction"] == "Positive" else 0,
                    "batch",
                    row.to_dict()
                )

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                " Download Predictions as CSV",
                data=csv,
                file_name="batch_predictions.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Error in prediction: {e}")

def history_page():
    st.title(" Prediction History")
    history = load_history()
    user_history = history[history["username"] == st.session_state["username"]]
    if user_history.empty:
        st.info("No history yet.")
    else:
        st.dataframe(user_history)

# =============================
# Main App
# =============================
def main_app():
    ensure_default_user()
    model = load_model()

    if "logged_in" not in st.session_state or not st.session_state["logged_in"]:
        login_page()
    else:
        st.sidebar.title(f"Welcome, {st.session_state['username']}")
        if "login_time" in st.session_state:
            st.sidebar.write(f"🕓 Logged in at: {st.session_state['login_time']}")

        # 🎨 Theme toggle
        theme = st.sidebar.selectbox("Theme", ["Dark", "Light"])
        if theme == "Dark":
            st.markdown(
                "<style>.stApp {background-color: #0e1117; color: white;}</style>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<style>.stApp {background-color: #ffffff; color: black;}</style>",
                unsafe_allow_html=True,
            )

        page = st.sidebar.radio(
            "Navigation",
            ["Dashboard", "Upload Dataset", "Prediction", "Batch Prediction", "Real-time", "History", "Logout"]
        )

        if page == "Dashboard":
            dashboard_page()
        elif page == "Upload Dataset":
            upload_dataset_page()
        elif page == "Prediction":
            prediction_page(model)
        elif page == "Batch Prediction":
            batch_prediction_page(model)
        elif page == "Real-time":
            realtime_page(model)
        elif page == "History":
            history_page()
        elif page == "Logout":
            st.session_state.clear()
            st.rerun()

if __name__ == "__main__":
    main_app()
