
import os

# Configure legacy Keras before importing TensorFlow
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import csv
import requests
import numpy as np
import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import tf_keras

from pathlib import Path
from PIL import Image, ImageOps
from io import StringIO


# ==========================================================
# 1. APPLICATION CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Landmark Recognition System",
    page_icon="🏛️",
    layout="wide"
)

MODEL_URL = (
    "https://tfhub.dev/google/on_device_vision/"
    "classifier/landmarks_classifier_asia_V1/1"
)

LABEL_URL = (
    "https://www.gstatic.com/aihub/tfhub/labelmaps/"
    "landmarks_classifier_asia_V1_label_map.csv"
)

IMAGE_SIZE = (321, 321)

BASE_DIR = Path(__file__).resolve().parent
LABEL_FILE = BASE_DIR / "landmarks_classifier_asia_V1_label_map.csv"


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main-title {
    text-align: center;
    color: #14213d;
    font-size: 36px;
    font-weight: bold;
    margin-bottom: 5px;
}

.sub-title {
    text-align: center;
    color: #64748b;
    font-size: 16px;
    margin-bottom: 25px;
}

.result-name {
    color: #14213d;
    font-size: 27px;
    font-weight: bold;
}

.result-score {
    color: #2563eb;
    font-size: 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. DOWNLOAD OFFICIAL LABEL MAP
# ==========================================================

@st.cache_data(ttl=86400, show_spinner=False)
def download_labels():

    response = requests.get(
        LABEL_URL,
        timeout=60
    )

    response.raise_for_status()

    csv_content = response.text

    # Save the downloaded CSV in the project folder
    LABEL_FILE.write_text(
        csv_content,
        encoding="utf-8"
    )

    reader = csv.DictReader(StringIO(csv_content))

    if not reader.fieldnames:
        raise ValueError("The label CSV is empty.")

    if "id" not in reader.fieldnames or "name" not in reader.fieldnames:
        raise ValueError(
            "The label CSV must contain id and name columns."
        )

    labels = {}

    for row in reader:

        if not row.get("id") or not row.get("name"):
            continue

        class_id = int(row["id"])

        labels[class_id] = row["name"].strip()

    if not labels:
        raise ValueError("No labels were loaded.")

    return labels


# ==========================================================
# 4. LOAD PRETRAINED GOOGLE MODEL
# ==========================================================

@st.cache_resource(show_spinner="Loading Google Landmark Model...")
def load_model():

    classifier = tf_keras.Sequential([

        hub.KerasLayer(
            MODEL_URL,
            input_shape=(321, 321, 3),
            output_key="predictions:logits",
            trainable=False
        )

    ])

    return classifier


# ==========================================================
# 5. IMAGE PREPROCESSING
# ==========================================================

def preprocess_image(uploaded_file):

    image = Image.open(uploaded_file)

    # Correct image orientation
    image = ImageOps.exif_transpose(image)

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image to 321 x 321
    resized_image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    # Convert image into NumPy array
    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    # Normalize pixel values
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image, image_array


# ==========================================================
# 6. LANDMARK PREDICTION
# ==========================================================

def predict_landmark(classifier, image_array, labels):

    # Run model
    predictions = classifier(
        image_array,
        training=False
    )

    scores = np.asarray(predictions)[0]

    if scores.ndim != 1:
        raise ValueError("Unexpected model output dimensions.")

    # Sort model output scores in descending order
    sorted_indices = np.argsort(scores)[::-1]

    # Match output indices with actual label IDs
    valid_indices = [
        int(index)
        for index in sorted_indices
        if int(index) in labels
    ]

    if not valid_indices:
        raise ValueError(
            "No prediction IDs match the downloaded label map."
        )

    # Get highest scoring prediction
    predicted_id = valid_indices[0]

    predicted_name = labels[predicted_id]

    predicted_score = float(scores[predicted_id])

    # Generate top five predictions
    top_results = []

    for class_id in valid_indices[:5]:

        top_results.append({

            "Rank": len(top_results) + 1,

            "Class ID": class_id,

            "Landmark Name": labels[class_id],

            "Raw Model Score": round(
                float(scores[class_id]), 6
            )

        })

    return (
        predicted_name,
        predicted_id,
        predicted_score,
        top_results,
        len(scores)
    )


# ==========================================================
# 7. MAIN APPLICATION
# ==========================================================

def main():

    # Page heading
    st.markdown(
        '<div class="main-title">'
        '🏛️ LANDMARK RECOGNITION SYSTEM'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'AI-Based Landmark Classification Using TensorFlow Hub'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # ------------------------------------------------------
    # SIDEBAR
    # ------------------------------------------------------

    with st.sidebar:

        st.header("Project Information")

        st.write(
            "This application recognizes Asian landmarks "
            "using Google's pretrained landmark classifier."
        )

        st.divider()

        st.subheader("Technologies")

        st.write("• Python")
        st.write("• TensorFlow")
        st.write("• TensorFlow Hub")
        st.write("• Streamlit")
        st.write("• NumPy")
        st.write("• Pillow")

        st.divider()

        st.subheader("Model Details")

        st.write("Input Size: 321 × 321")
        st.write("Image Format: RGB")
        st.write("Normalization: 0 to 1")
        st.write("Model Region: Asia")

        st.info(
            "The model predicts only classes included "
            "in its pretrained landmark label map."
        )

    # ------------------------------------------------------
    # IMAGE UPLOAD
    # ------------------------------------------------------

    st.subheader("Upload Landmark Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is None:

        st.info(
            "Upload a landmark image to start recognition."
        )

        st.markdown("### How to use")

        st.write("1. Upload a landmark image.")
        st.write("2. Preview the uploaded image.")
        st.write("3. Click Predict Landmark.")
        st.write("4. View the prediction and top five results.")

        return

    # ------------------------------------------------------
    # IMAGE PROCESSING
    # ------------------------------------------------------

    try:

        original_image, image_array = preprocess_image(
            uploaded_file
        )

    except Exception as error:

        st.error(f"Image processing failed: {error}")

        return

    # ------------------------------------------------------
    # IMAGE PREVIEW AND DETAILS
    # ------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            original_image,
            width="stretch"
        )

    with col2:

        st.subheader("Image Information")

        st.write(f"**File Name:** {uploaded_file.name}")

        st.write(
            f"**Image Width:** {original_image.width} pixels"
        )

        st.write(
            f"**Image Height:** {original_image.height} pixels"
        )

        st.write("**Image Format:** RGB")

        st.write("**Model Input:** 321 × 321")

    st.divider()

    # ------------------------------------------------------
    # PREDICTION BUTTON
    # ------------------------------------------------------

    predict_button = st.button(
        "🔍 Predict Landmark",
        type="primary",
        width="stretch"
    )

    if predict_button:

        try:

            with st.spinner(
                "Loading model and predicting landmark..."
            ):

                # Load model
                classifier = load_model()

                # Download/load labels
                labels = download_labels()

                # Predict landmark
                (
                    predicted_name,
                    predicted_id,
                    predicted_score,
                    top_results,
                    output_count
                ) = predict_landmark(
                    classifier,
                    image_array,
                    labels
                )

            # --------------------------------------------------
            # PREDICTION RESULT
            # --------------------------------------------------

            st.success("Prediction completed successfully!")

            st.subheader("Prediction Result")

            with st.container(border=True):

                st.markdown(
                    f'<div class="result-name">'
                    f'🏛️ {predicted_name}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.write("")

                st.markdown(
                    f'<div class="result-score">'
                    f'Raw Model Score: {predicted_score:.6f}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.write("")

                st.write(
                    f"**Predicted Class ID:** {predicted_id}"
                )

            st.divider()

            # --------------------------------------------------
            # TOP FIVE PREDICTIONS
            # --------------------------------------------------

            st.subheader("Top 5 Landmark Predictions")

            st.caption(
                "Results are ranked by raw model output score. "
                "These values are not accuracy percentages."
            )

            st.dataframe(
                top_results,
                width="stretch",
                hide_index=True
            )

            st.divider()

            # --------------------------------------------------
            # MODEL INFORMATION
            # --------------------------------------------------

            st.subheader("Model Information")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Output Classes",
                output_count
            )

            col2.metric(
                "Label Entries",
                len(labels)
            )

            col3.metric(
                "Predicted Class ID",
                predicted_id
            )

            if output_count != len(labels):

                st.warning(
                    "Model output count and label count differ. "
                    "Check that the model and label map correspond "
                    "to the same version."
                )

            st.info(
                "Raw Model Score is the model output for a class. "
                "It is not model accuracy or a calibrated "
                "confidence percentage."
            )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )

            st.exception(error)


# ==========================================================
# 8. RUN APPLICATION
# ==========================================================

if __name__ == "__main__":

    main()
