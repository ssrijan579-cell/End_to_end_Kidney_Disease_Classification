
import streamlit as st
import tensorflow as tf
import numpy as np

from pathlib import Path
from PIL import Image


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Kidney Disease Classification",
    page_icon="🩺",
    layout="wide"
)


# ==========================================
# CONSTANTS
# ==========================================

MODEL_PATH = Path("artifacts/training/model.h5")

CLASS_NAMES = [
    "Cyst",
    "Normal",
    "Stone",
    "Tumor"
]


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
.block-container {
    padding-top: 2rem;
}
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #12304a;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
.result-card {
    background-color: #eaf5ff;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #c7e3ff;
}
.disclaimer {
    background-color: #fff7ed;
    padding: 15px;
    border-radius: 10px;
    color: #9a3412;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_prediction_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# PREDICTION
# ==========================================

def predict_image(image, model):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    probabilities = predictions[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            name: float(probability)
            for name, probability in zip(
                CLASS_NAMES,
                probabilities
            )
        }
    }


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Kidney Disease Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Deep Learning Based Kidney CT Image Classification using VGG16</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🩺 Kidney AI")

    st.write(
        "An educational deep learning project "
        "for classifying kidney CT scan images."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Architecture:** VGG16")

    st.write("**Framework:** TensorFlow / Keras")

    st.write("**Input size:** 224 × 224")

    st.write("**Classes:** 4")

    st.divider()

    st.subheader("Supported Classes")

    for class_name in CLASS_NAMES:
        st.write(f"• {class_name}")


# ==========================================
# MAIN INTERFACE
# ==========================================

left_column, right_column = st.columns(
    [1, 1],
    gap="large"
)


with left_column:

    st.subheader("Upload CT Scan")

    uploaded_file = st.file_uploader(
        "Choose a kidney CT image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Kidney CT Image",
            use_container_width=True
        )


with right_column:

    st.subheader("Prediction Results")

    if uploaded_file:

        if st.button(
            "Predict Kidney Condition",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner("Analyzing CT image..."):

                    model = load_prediction_model()

                    result = predict_image(
                        image,
                        model
                    )

                st.session_state["prediction_result"] = result

                st.session_state["prediction_filename"] = uploaded_file.name

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    else:

        st.info(
            "Upload a CT image to start prediction."
        )


# ==========================================
# DISPLAY RESULTS
# ==========================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    st.divider()

    st.subheader("Classification Result")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Class",
            result["predicted_class"]
        )

    with col2:

        st.metric(
            "Model Confidence",
            f"{result['confidence'] * 100:.2f}%"
        )

    st.subheader("Class-wise Probabilities")

    probability_data = {
        "Class": list(result["probabilities"].keys()),
        "Probability": [
            value * 100
            for value in result["probabilities"].values()
        ]
    }

    st.bar_chart(
        probability_data,
        x="Class",
        y="Probability",
        y_label="Probability (%)"
    )

    with st.expander("View detailed prediction values"):

        for name, probability in result["probabilities"].items():

            st.write(
                f"**{name}:** {probability * 100:.2f}%"
            )

    st.caption(
        f"Image: {st.session_state['prediction_filename']}"
    )


# ==========================================
# MEDICAL DISCLAIMER
# ==========================================

st.divider()

st.warning(
    "Medical Disclaimer: This application is an educational "
    "deep learning project. Its predictions are not a medical "
    "diagnosis and must not replace professional medical evaluation."
)


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    "<center>Kidney Disease Classification | VGG16 | Deep Learning Project</center>",
    unsafe_allow_html=True
)

