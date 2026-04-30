"""
AdPredictor CLI — Train the self-learning model and predict ad clicks.

Usage
-----
    # Train the model and save it
    python predict.py --train

    # Predict with custom values
    python predict.py --predict \
        --time-on-site 60 \
        --age 30 \
        --income 55000 \
        --internet-usage 200 \
        --male 1

    # Interactive mode (prompts for each value)
    python predict.py --interactive
"""

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "self_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "advertising.csv")

FEATURE_COLS = [
    "Daily Time Spent on Site",
    "Age",
    "Area Income",
    "Daily Internet Usage",
    "Male",
]


def load_data():
    """Load and clean the advertising dataset."""
    df = pd.read_csv(DATA_PATH)
    df_clean = df.drop(["Ad Topic Line", "City", "Country", "Timestamp"], axis=1)
    X = df_clean[FEATURE_COLS]
    y = df_clean["Clicked on Ad"]
    return X, y


def train_model(verbose=True):
    """Train the self-learning model, evaluate it, and save artefacts."""
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Simulate semi-supervised setting: hide 30 % of labels
    y_train_sl = y_train.values.copy()
    rng = np.random.RandomState(42)
    y_train_sl[rng.rand(len(y_train_sl)) < 0.3] = -1

    base_lr = LogisticRegression(solver="liblinear", random_state=42)
    model = SelfTrainingClassifier(base_lr, threshold=0.8)
    model.fit(X_train_scaled, y_train_sl)

    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)

    if verbose:
        print(f"Model accuracy: {acc:.2%}")
        print()
        print(classification_report(y_test, preds, target_names=["No Click", "Click"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    if verbose:
        print(f"Model saved to {MODEL_PATH}")
        print(f"Scaler saved to {SCALER_PATH}")

    return model, scaler


def load_model():
    """Load a previously trained model and scaler from disk."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("No saved model found. Training a new one first ...\n")
        return train_model()

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict(model, scaler, features: dict):
    """Return prediction and probability for a single sample."""
    row = pd.DataFrame([features], columns=FEATURE_COLS)
    row_scaled = scaler.transform(row)
    pred = model.predict(row_scaled)[0]
    prob = model.predict_proba(row_scaled)[0]
    return pred, prob


def interactive_mode():
    """Prompt the user for feature values and display the prediction."""
    model, scaler = load_model()

    print("\n--- Interactive Ad-Click Prediction ---\n")
    try:
        time_on_site = float(input("Daily Time Spent on Site (minutes): "))
        age = int(input("Age: "))
        income = float(input("Area Income ($): "))
        internet_usage = float(input("Daily Internet Usage (minutes): "))
        male = int(input("Gender (1 = Male, 0 = Female): "))
    except (ValueError, EOFError):
        print("Invalid input. Please enter numeric values.")
        sys.exit(1)

    features = {
        "Daily Time Spent on Site": time_on_site,
        "Age": age,
        "Area Income": income,
        "Daily Internet Usage": internet_usage,
        "Male": male,
    }

    pred, prob = predict(model, scaler, features)
    label = "CLICK" if pred == 1 else "NO CLICK"
    confidence = prob[pred] * 100

    print(f"\nPrediction : {label}")
    print(f"Confidence : {confidence:.1f}%")
    print(f"Probability: No Click {prob[0]:.2%} | Click {prob[1]:.2%}")


def cli_predict(args):
    """Predict from CLI arguments."""
    model, scaler = load_model()

    features = {
        "Daily Time Spent on Site": args.time_on_site,
        "Age": args.age,
        "Area Income": args.income,
        "Daily Internet Usage": args.internet_usage,
        "Male": args.male,
    }

    pred, prob = predict(model, scaler, features)
    label = "CLICK" if pred == 1 else "NO CLICK"
    confidence = prob[pred] * 100

    print(f"Prediction : {label}")
    print(f"Confidence : {confidence:.1f}%")
    print(f"Probability: No Click {prob[0]:.2%} | Click {prob[1]:.2%}")


def main():
    parser = argparse.ArgumentParser(
        description="AdPredictor — Train and predict ad clicks from the CLI."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", action="store_true", help="Train and save the model")
    group.add_argument("--predict", action="store_true", help="Predict using CLI args")
    group.add_argument(
        "--interactive", action="store_true", help="Interactive prediction mode"
    )

    parser.add_argument("--time-on-site", type=float, help="Daily Time Spent on Site")
    parser.add_argument("--age", type=int, help="User age")
    parser.add_argument("--income", type=float, help="Area Income")
    parser.add_argument("--internet-usage", type=float, help="Daily Internet Usage")
    parser.add_argument("--male", type=int, choices=[0, 1], help="1 = Male, 0 = Female")

    args = parser.parse_args()

    if args.train:
        train_model()
    elif args.interactive:
        interactive_mode()
    elif args.predict:
        missing = [
            f
            for f in ("time_on_site", "age", "income", "internet_usage", "male")
            if getattr(args, f) is None
        ]
        if missing:
            parser.error(
                f"--predict requires all feature flags: --{', --'.join(f.replace('_', '-') for f in missing)}"
            )
        cli_predict(args)


if __name__ == "__main__":
    main()
