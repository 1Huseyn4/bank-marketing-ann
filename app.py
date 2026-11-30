import pickle
import pandas as pd
import streamlit as st
import tensorflow as tf

@st.cache_resource
def load_artifacts():
    def load(path):
        with open(path, "rb") as file:
            return pickle.load(file)

    model = tf.keras.models.load_model("model.keras")
    return (
        model,
        load("label_encoder.pkl"),
        load("onehot_encoder.pkl"),
        load("scaler.pkl"),
        load("threshold.pkl"),
    )

model, label_encoders, ohe, scaler, threshold = load_artifacts()
options = dict(zip(ohe.feature_names_in_, ohe.categories_))

st.title("Term Deposit Prediction")

customer = {
    "age": st.slider("Age", 18, 95, 35),
    "job": st.selectbox("Job", options["job"]),
    "marital": st.selectbox("Marital status", options["marital"]),
    "education": st.selectbox("Education", options["education"]),
    "default": st.selectbox("Has credit in default?", ["no", "yes"]),
    "balance": st.number_input("Average yearly balance (EUR)", value=1500),
    "housing": st.selectbox("Housing loan?", ["no", "yes"]),
    "loan": st.selectbox("Personal loan?", ["no", "yes"]),
    "contact": st.selectbox("Contact type", options["contact"]),
    "day": st.slider("Day of month", 1, 31, 15),
    "month": st.selectbox("Month", options["month"]),
    "campaign": st.number_input("Contacts in this campaign", min_value=1, value=1),
    "pdays": st.number_input("Days since previous contact (-1 = never)", min_value=-1, value=-1),
    "previous": st.number_input("Previous contacts", min_value=0, value=0),
    "poutcome": st.selectbox("Previous campaign outcome", options["poutcome"]),
}

if st.button("Predict"):
    input_df = pd.DataFrame([customer])

    for col in ["default", "housing", "loan"]:
        input_df[col] = label_encoders[col].transform(input_df[col])

    cat_cols = list(ohe.feature_names_in_)
    encoded = pd.DataFrame(
        ohe.transform(input_df[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=input_df.index,
    )

    final_df = pd.concat([input_df.drop(columns=cat_cols), encoded], axis=1)
    final_df = final_df[scaler.feature_names_in_]
    input_scaled = scaler.transform(final_df)

    probability = float(model.predict(input_scaled)[0][0])

    st.metric("Probability of subscription", f"{probability:.1%}")
    st.caption(f"Decision threshold: {threshold:.0%}")

    if probability >= threshold:
        st.success("Yes: this customer is worth calling.")
    else:
        st.warning("No: this customer is unlikely to subscribe.")