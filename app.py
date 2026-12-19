import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Hotel Cancellation Predictor",
    page_icon="🏨",
    layout="wide",
)

MODEL_PATH = Path("models/model_pipeline.pkl")


@st.cache_resource
def load_artifact(path: Path):
    if not path.exists():
        st.error(f"Model file not found at `{path}`. Make sure `models/model_pipeline.pkl` exists.")
        st.stop()
    return joblib.load(path)


artifact = load_artifact(MODEL_PATH)

# Handle both a direct Pipeline object and a dictionary containing {"pipeline": ...}
if isinstance(artifact, dict):
    pipeline = artifact.get("pipeline") or artifact.get("model")
    feature_names = artifact.get("features") or artifact.get("feature_names")
else:
    pipeline = artifact
    feature_names = getattr(pipeline, "feature_names_in_", None)

if pipeline is None:
    st.error("Could not find a valid pipeline inside `models/model_pipeline.pkl`.")
    st.stop()

st.title("🏨 Hotel Booking Cancellation Predictor")
st.write("Predict whether a hotel reservation will be canceled based on booking details.")

# Default values covering standard hotel_booking.csv features
DEFAULT_FEATURES = {
    "hotel": ("Resort Hotel", ["Resort Hotel", "City Hotel"]),
    "lead_time": (45, 0, 730),
    "arrival_date_year": (2017, 2015, 2026),
    "arrival_date_month": (
        "July",
        [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
    ),
    "arrival_date_week_number": (28, 1, 53),
    "arrival_date_day_of_month": (15, 1, 31),
    "stays_in_weekend_nights": (1, 0, 20),
    "stays_in_week_nights": (2, 0, 50),
    "adults": (2, 1, 10),
    "children": (0, 0, 10),
    "babies": (0, 0, 5),
    "meal": ("BB", ["BB", "FB", "HB", "SC", "Undefined"]),
    "country": ("PRT", None),
    "market_segment": (
        "Online TA",
        ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"],
    ),
    "distribution_channel": ("TA/TO", ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]),
    "is_repeated_guest": (0, [0, 1]),
    "previous_cancellations": (0, 0, 30),
    "previous_bookings_not_canceled": (0, 0, 80),
    "reserved_room_type": ("A", ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"]),
    "assigned_room_type": ("A", ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "P"]),
    "booking_changes": (0, 0, 25),
    "deposit_type": ("No Deposit", ["No Deposit", "Non Refund", "Refundable"]),
    "agent": (9.0, 0.0, 600.0),
    "company": (0.0, 0.0, 600.0),
    "days_in_waiting_list": (0, 0, 400),
    "customer_type": ("Transient", ["Transient", "Transient-Party", "Contract", "Group"]),
    "adr": (100.0, 0.0, 1000.0),
    "required_car_parking_spaces": (0, 0, 8),
    "total_of_special_requests": (0, 0, 5),
}

# Use only the columns your trained pipeline expects (falls back to all defaults if unknown)
active_features = list(feature_names) if feature_names is not None else list(DEFAULT_FEATURES.keys())

tab1, tab2 = st.tabs(["Single Booking Prediction", "Batch CSV Prediction"])

with tab1:
    st.subheader("Enter Booking Details")
    with st.form("single_prediction_form"):
        cols = st.columns(3)
        user_inputs = {}

        for idx, col_name in enumerate(active_features):
            col = cols[idx % 3]
            label = col_name.replace("_", " ").title()

            if col_name in DEFAULT_FEATURES:
                spec = DEFAULT_FEATURES[col_name]
                default_val = spec[0]

                if len(spec) == 2 and isinstance(spec[1], list):
                    user_inputs[col_name] = col.selectbox(label, spec[1], index=spec[1].index(default_val))
                elif len(spec) == 2 and spec[1] is None:
                    user_inputs[col_name] = col.text_input(label, value=str(default_val))
                elif isinstance(default_val, float):
                    user_inputs[col_name] = col.number_input(
                        label, min_value=float(spec[1]), max_value=float(spec[2]), value=default_val
                    )
                else:
                    user_inputs[col_name] = col.number_input(
                        label, min_value=int(spec[1]), max_value=int(spec[2]), value=int(default_val), step=1
                    )
            else:
                # Fallback for any custom engineered columns in your pipeline
                user_inputs[col_name] = col.text_input(label, value="0")

        submitted = st.form_submit_button("Predict Cancellation", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([user_inputs])
        try:
            pred = int(pipeline.predict(input_df)[0])
            prob = (
                float(pipeline.predict_proba(input_df)[0][1])
                if hasattr(pipeline, "predict_proba")
                else None
            )

            st.divider()
            if pred == 1:
                st.error("⚠️ **Prediction: Likely to Cancel**")
            else:
                st.success("✅ **Prediction: Likely to Check In (Not Canceled)**")

            if prob is not None:
                st.metric("Cancellation Probability", f"{prob * 100:.2f}%")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

with tab2:
    st.subheader("Upload Bookings CSV")
    uploaded_file = st.file_uploader("Upload a CSV file with booking features", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:", batch_df.head())

        if st.button("Run Batch Prediction"):
            try:
                X_batch = batch_df[active_features] if all(c in batch_df.columns for c in active_features) else batch_df
                preds = pipeline.predict(X_batch)
                results_df = batch_df.copy()
                results_df["predicted_is_canceled"] = preds

                if hasattr(pipeline, "predict_proba"):
                    results_df["cancellation_probability"] = pipeline.predict_proba(X_batch)[:, 1].round(4)

                st.dataframe(results_df.head(50), use_container_width=True)
                csv_out = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions CSV",
                    data=csv_out,
                    file_name="hotel_cancellation_predictions.csv",
                    mime="text/csv",
                )
            except Exception as e:
                st.error(f"Batch prediction failed: {e}")
