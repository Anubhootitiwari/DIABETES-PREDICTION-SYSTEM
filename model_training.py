import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

def train_model(df, model_path="diabetes_model.pkl", scaler_path="scaler.pkl"):
    """
    Train RandomForest model on given DataFrame and save model & scaler.
    Returns test accuracy.
    """
    # Target column = Outcome
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_scaled, y_train)

    # Save model & scaler
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    acc = model.score(X_test_scaled, y_test)
    print(f"✅ Model trained with accuracy: {acc:.2f}")

    return acc

