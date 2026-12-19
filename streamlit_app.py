import pickle
import xgboost as xgb
import streamlit as st

st.set_page_config(
    page_title="Heating Load Prediction",
    page_icon="🏠",
    layout="centered",
)


@st.cache_resource
def load_model():
    with open("model.bin", "rb") as f_in:
        dv, model = pickle.load(f_in)
    return dv, model


def predict_heating_load(dv, model, features: dict) -> float:
    X = dv.transform([features])
    feature_names = dv.get_feature_names_out().tolist()
    dmatrix = xgb.DMatrix(X, feature_names=feature_names)
    y_pred = model.predict(dmatrix)
    return float(y_pred[0])


dv, model = load_model()

st.title("🏠 Energy Efficiency — Heating Load Prediction")
st.write(
    "Predict the **Heating Load (Y1, kWh/m²)** of a residential building "
    "from its architectural geometry and physical attributes."
)

with st.form("prediction_form"):
    st.subheader("Building Features")

    col1, col2 = st.columns(2)

    with col1:
        X1 = st.number_input(
            "X1 — Relative Compactness", min_value=0.0, max_value=1.0, value=0.62, step=0.01
        )
        X2 = st.number_input(
            "X2 — Surface Area (m²)", min_value=0.0, value=808.5, step=1.0
        )
        X3 = st.number_input(
            "X3 — Wall Area (m²)", min_value=0.0, value=367.5, step=1.0
        )
        X4 = st.number_input(
            "X4 — Roof Area (m²)", min_value=0.0, value=220.5, step=1.0
        )

    with col2:
        X5 = st.number_input(
            "X5 — Overall Height (m)", min_value=0.0, value=3.5, step=0.1
        )
        X6 = st.selectbox(
            "X6 — Orientation", options=[2, 3, 4, 5], index=1
        )
        X7 = st.number_input(
            "X7 — Glazing Area", min_value=0.0, max_value=1.0, value=0.4, step=0.05
        )
        X8 = st.selectbox(
            "X8 — Glazing Area Distribution", options=[0, 1, 2, 3, 4, 5], index=4
        )

    submitted = st.form_submit_button("Predict Heating Load")

if submitted:
    features = {
        "X1": X1,
        "X2": X2,
        "X3": X3,
        "X4": X4,
        "X5": X5,
        "X6": X6,
        "X7": X7,
        "X8": X8,
    }
    try:
        prediction = predict_heating_load(dv, model, features)
        st.success(f"### Predicted Heating Load: **{prediction:.2f} kWh/m²**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")