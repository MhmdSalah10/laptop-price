from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Laptop Price & Tier Predictor", layout="centered")

BASE_DIR = Path(__file__).resolve().parent

# Dataset prices are in INR; convert to USD and EGP for display
INR_TO_USD = 0.0118
INR_TO_EGP = 0.58


def extract_cpu_brand(text):
    text = str(text)
    if "Intel Core i7" in text:
        return "Intel Core i7"
    if "Intel Core i5" in text:
        return "Intel Core i5"
    if "Intel Core i3" in text:
        return "Intel Core i3"
    if "Intel" in text:
        return "Other Intel"
    return "AMD"


def simplify_os(text):
    text = str(text)
    if "Windows" in text:
        return "Windows"
    if "Mac" in text or "macOS" in text:
        return "Mac"
    if "Linux" in text:
        return "Linux"
    return "Other/No OS"


def train_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(how="all").reset_index(drop=True)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.replace("?", np.nan)

    df["Ram"] = df["Ram"].str.replace("GB", "", regex=False).astype(float)
    df["Weight"] = pd.to_numeric(df["Weight"].str.replace("kg", "", regex=False), errors="coerce")
    df["Inches"] = pd.to_numeric(df["Inches"], errors="coerce")

    df.loc[(df["Inches"] > 20) | (df["Inches"] < 10), "Inches"] = np.nan
    df.loc[(df["Weight"] > 5.0) | (df["Weight"] < 0.5), "Weight"] = np.nan

    df["Memory"] = df["Memory"].fillna(df["Memory"].mode()[0])
    df["Inches"] = df["Inches"].fillna(df["Inches"].median())
    df["Weight"] = df["Weight"].fillna(df["Weight"].median())

    df["Touchscreen"] = df["ScreenResolution"].apply(lambda x: 1 if "Touchscreen" in str(x) else 0)
    df["IPS_Panel"] = df["ScreenResolution"].apply(lambda x: 1 if "IPS" in str(x) else 0)

    res_split = df["ScreenResolution"].str.extract(r"(\d+)x(\d+)")
    df["Total_Pixels"] = pd.to_numeric(res_split[0]) * pd.to_numeric(res_split[1])

    df["CPU_GHz"] = pd.to_numeric(df["Cpu"].str.extract(r"(\d+(?:\.\d+)?)GHz")[0], errors="coerce")
    df["CPU_GHz"] = df["CPU_GHz"].fillna(df["CPU_GHz"].median())

    df["CPU_Brand"] = df["Cpu"].apply(extract_cpu_brand)
    df["Has_SSD"] = df["Memory"].apply(lambda x: 1 if "SSD" in str(x) else 0)
    df["GPU_Brand"] = df["Gpu"].apply(lambda x: str(x).split()[0].strip())
    df["OpSys_Clean"] = df["OpSys"].apply(simplify_os)

    price_threshold = df["Price"].quantile(0.80)
    df["Is_Premium"] = (df["Price"] >= price_threshold).astype(int)

    numeric_features = ["Inches", "Ram", "Weight", "Touchscreen", "IPS_Panel", "Total_Pixels", "CPU_GHz", "Has_SSD"]
    categorical_features = ["Company", "TypeName", "CPU_Brand", "GPU_Brand", "OpSys_Clean"]
    selected_features = numeric_features + categorical_features

    X = df[selected_features].copy()
    y_clf = df["Is_Premium"].copy()
    y_reg = df["Price"].copy()

    def build_preprocessor():
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        return ColumnTransformer([
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features)
        ])

    X_train_clf, _, y_train_clf, _ = train_test_split(X, y_clf, test_size=0.20, random_state=42, stratify=y_clf)
    X_train_reg, _, y_train_reg, _ = train_test_split(X, y_reg, test_size=0.20, random_state=42)

    clf_pipeline = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    clf_pipeline.fit(X_train_clf, y_train_clf)

    reg_pipeline = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestRegressor(n_estimators=200, random_state=42))
    ])
    reg_pipeline.fit(X_train_reg, y_train_reg)

    return {
        "clf_pipeline": clf_pipeline,
        "reg_pipeline": reg_pipeline,
        "best_clf_name": "Random Forest",
        "best_reg_name": "Random Forest Regressor",
        "feature_names": selected_features,
        "target_names": {0: "Standard", 1: "Premium"}
    }


@st.cache_resource
def load_artifact():
    model_path = BASE_DIR / "best_laptop_models.joblib"
    if model_path.exists():
        try:
            return joblib.load(model_path)
        except Exception:
            pass

    csv_path = BASE_DIR / "uncleaned electronics Price.csv"
    if csv_path.exists():
        return train_from_csv(csv_path)

    raise FileNotFoundError("Put either 'uncleaned electronics Price.csv' or 'best_laptop_models.joblib' in the app folder.")


artifact = load_artifact()
clf_pipeline = artifact["clf_pipeline"]
reg_pipeline = artifact["reg_pipeline"]
FEATURE_NAMES = artifact["feature_names"]
TARGET_NAMES = {int(k): v for k, v in artifact["target_names"].items()}

st.title("Laptop Price & Tier Prediction")
st.write(
    f"Classification model: {artifact['best_clf_name']} | "
    f"Regression model: {artifact['best_reg_name']}"
)

col1, col2 = st.columns(2)

with col1:
    company = st.selectbox(
        "Company",
        ["Dell", "Lenovo", "HP", "Asus", "Acer", "MSI", "Apple", "Toshiba", "Samsung", "Razer", "Huawei", "Xiaomi", "Other"]
    )
    type_name = st.selectbox(
        "Laptop Type",
        ["Notebook", "Gaming", "Ultrabook", "2 in 1 Convertible", "Workstation", "Netbook"]
    )
    cpu_brand = st.selectbox(
        "CPU Brand",
        ["Intel Core i7", "Intel Core i5", "Intel Core i3", "Other Intel", "AMD"]
    )
    gpu_brand = st.selectbox("GPU Brand", ["Intel", "Nvidia", "AMD"])
    os_clean = st.selectbox("Operating System", ["Windows", "Mac", "Linux", "Other/No OS"])
    ram = st.selectbox("RAM (GB)", [4, 6, 8, 12, 16, 24, 32, 64], index=2)

with col2:
    inches = st.number_input("Screen Size (Inches)", min_value=10.0, max_value=20.0, value=15.6, step=0.1)
    weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
    cpu_ghz = st.number_input("CPU Speed (GHz)", min_value=0.8, max_value=4.5, value=2.5, step=0.1)
    resolution = st.selectbox(
        "Screen Resolution",
        ["1366x768", "1920x1080", "2560x1440", "2560x1600", "2880x1800", "3840x2160"],
        index=1
    )
    touchscreen = st.checkbox("Touchscreen")
    ips_panel = st.checkbox("IPS Panel")
    has_ssd = st.checkbox("Has SSD", value=True)

width, height = map(int, resolution.split("x"))
total_pixels = width * height

if st.button("Predict", type="primary"):
    input_data = {
        "Inches": float(inches),
        "Ram": float(ram),
        "Weight": float(weight),
        "Touchscreen": int(touchscreen),
        "IPS_Panel": int(ips_panel),
        "Total_Pixels": float(total_pixels),
        "CPU_GHz": float(cpu_ghz),
        "Has_SSD": int(has_ssd),
        "Company": company,
        "TypeName": type_name,
        "CPU_Brand": cpu_brand,
        "GPU_Brand": gpu_brand,
        "OpSys_Clean": os_clean
    }

    input_df = pd.DataFrame([[input_data[col] for col in FEATURE_NAMES]], columns=FEATURE_NAMES)

    predicted_inr = float(reg_pipeline.predict(input_df)[0])
    predicted_usd = predicted_inr * INR_TO_USD
    predicted_egp = predicted_inr * INR_TO_EGP

    class_id = int(clf_pipeline.predict(input_df)[0])
    tier = TARGET_NAMES[class_id]

    st.divider()
    res_col1, res_col2, res_col3 = st.columns(3)
    res_col1.metric("Predicted Price (USD)", f"${predicted_usd:,.2f}")
    res_col2.metric("Predicted Price (EGP)", f"{predicted_egp:,.0f} EGP")
    res_col3.metric("Price Tier", tier)

    if hasattr(clf_pipeline, "predict_proba"):
        probs = clf_pipeline.predict_proba(input_df)[0]
        prob_df = pd.DataFrame({
            "Tier": [TARGET_NAMES[int(cid)] for cid in clf_pipeline.classes_],
            "Probability": [round(float(p), 4) for p in probs]
        })
        st.subheader("Class Probabilities")
        st.dataframe(prob_df, hide_index=True, use_container_width=True)
