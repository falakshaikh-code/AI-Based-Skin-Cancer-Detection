import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
from gradcam import generate_gradcam
import matplotlib.pyplot as plt

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Skin Cancer Detection AI",
    page_icon="🔬",
    layout="wide"
)

MODEL_PATH = Path("model/skin_cancer_model_improved.keras")
IMG_SIZE = 224
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0B1020 0%, #151B35 50%, #202044 100%);
    color: #F4F1FF;
}
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11152B, #201C3D);
}
.hero {
    background: linear-gradient(120deg, #171D3B, #34265C);
    padding: 36px 24px;
    border-radius: 20px;
    text-align: center;
    color: white;
    margin-bottom: 28px;
    border: 1px solid #514477;
}
.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
}
.hero p {
    color: #D8D0F5;
    font-size: 17px;
}
.section {
    background: rgba(35, 39, 72, 0.85);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #514477;
    margin-bottom: 18px;
    color: #F4F1FF;
}
.stButton > button {
    background: linear-gradient(90deg, #6850A5, #087E8B);
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 44px;
    font-weight: bold;
}
.stButton > button:hover {
    background: #8065C5;
    color: white;
}
.footer {
    text-align: center;
    color: #B9A5FF;
    padding: 24px 0 8px;
    border-top: 1px solid #514477;
    margin-top: 35px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)
# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🔬 Skin Cancer Detection AI</h1>
    <p>AI-powered skin lesion image classification</p>
    <p>Computer Science Academic Project</p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Educational prototype only. This application cannot diagnose "
    "skin cancer or replace professional medical assessment."
)
# ---------------- ABOUT THE PROJECT ----------------

st.markdown("---")
st.markdown("## 📖 About the Project")

st.write(
    """
    Skin Cancer Detection AI is an academic project that uses
    Deep Learning and Convolutional Neural Networks (CNN)
    to classify skin lesion images into two categories:
    Benign and Malignant.

    The application allows users to upload a skin image and
    view the model's predicted class. It also provides Grad-CAM
    visualization to highlight image regions influencing
    the model's output.
    """
)

about_col1, about_col2 = st.columns(2)

with about_col1:
    st.markdown("### 🎯 Project Objectives")
    st.write("- Classify skin lesion images.")
    st.write("- Apply CNN-based image classification.")
    st.write("- Visualize model predictions using Grad-CAM.")
    st.write("- Display model evaluation results.")

with about_col2:
    st.markdown("### ⚙️ Technologies Used")
    st.write("- Python")
    st.write("- TensorFlow and Keras")
    st.write("- Streamlit")
    st.write("- NumPy and Pandas")
    st.write("- Matplotlib and Scikit-learn")

st.caption(
    "This project is an educational prototype and is not "
    "intended for medical diagnosis."
)
# ---------------- PROJECT ARCHITECTURE ----------------

st.markdown("---")
st.markdown("## 🏗️ Project Architecture")

st.graphviz_chart("""
digraph SkinCancerAI {
    rankdir=TB;
    node [shape=box, style="rounded,filled",
          color="#087e8b", fontname="Arial"];

    A [label="User Uploads Skin Image", fillcolor="#dceef8"];
    B [label="Image Preprocessing\\nResize 224x224, RGB, Normalize",
       fillcolor="#dceef8"];
    C [label="Trained CNN Model\\nTensorFlow / Keras",
       fillcolor="#c9eee8"];
    D [label="Prediction Output\\nBenign or Malignant",
       fillcolor="#dceef8"];
    E [label="Grad-CAM Visualization\\nHeatmap and Overlay",
       fillcolor="#c9eee8"];
    F [label="Streamlit Dashboard\\nDisplay Results",
       fillcolor="#dceef8"];
    G [label="Prediction History\\nCSV and PDF Reports",
       fillcolor="#dceef8"];

    A -> B -> C -> D -> E -> F -> G;
}
""", use_container_width=True)

# ---------------- LOAD EXISTING MODEL ----------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. "
            "Check that the model folder is in your project."
        )
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

# ---------------- IMAGE UPLOAD ----------------
st.markdown("## 📤 Upload a Skin Image")
st.write("Choose a JPG, JPEG, or PNG image to test your trained model.")

uploaded_file = st.file_uploader(
    "Select image",
    type=["jpg", "jpeg", "png"],
    key="skin_image"
)

if st.button("🗑️ Clear Image"):
    st.session_state.pop("skin_image", None)
    st.rerun()

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1, 1], gap="large")

        with left:
            st.markdown("### Uploaded Image")
            st.image(
                image,
                caption="Image selected for analysis",
                width="stretch"
            )

        with right:
            st.markdown("### Image Information")
            st.write(f"**Image size:** {image.width} × {image.height}")
            st.write(f"**File type:** {uploaded_file.type}")
            st.write(f"**File name:** {uploaded_file.name}")

            predict_clicked = st.button(
                "🔍 Analyze Image",
                type="primary",
                width="stretch"
            )

        if predict_clicked:
            
            with st.spinner("Processing image..."):
                resized = image.resize((IMG_SIZE, IMG_SIZE))
                array = np.asarray(
                    resized,
                    dtype=np.float32
                ) / 255.0

                array = np.expand_dims(array, axis=0)

                score = float(
                    model.predict(array, verbose=0)[0][0]
                )

                heatmap = generate_gradcam(model, array)

            if score >= 0.5:
                result = "Malignant class"
                class_output = score
            else:
                result = "Benign class"
                class_output = 1 - score

            st.markdown("---")
            st.markdown("## 🔥 Grad-CAM Visualization")

            # Resize heatmap to original image dimensions
            heatmap_resized = tf.image.resize(
                heatmap[..., np.newaxis],
                (image.height, image.width)
            ).numpy().squeeze()

            heatmap_resized = np.clip(heatmap_resized, 0, 1)

            # Convert heatmap into RGB colors
            heatmap_colored = plt.get_cmap("jet")(
                heatmap_resized
            )[..., :3]

            # Create overlay
            original_array = np.asarray(image).astype(np.float32) / 255.0

            overlay = (
                0.6 * original_array +
                0.4 * heatmap_colored
            )

            overlay = np.clip(overlay, 0, 1)

            # Display three images
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(image)
            axes[0].set_title("Original Image")
            axes[0].axis("off")

            axes[1].imshow(heatmap_resized, cmap="jet", interpolation="bilinear")
            axes[1].set_title("Grad-CAM Heatmap")
            axes[1].axis("off")

            axes[2].imshow(overlay)
            axes[2].set_title("Grad-CAM Overlay")
            axes[2].axis("off")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            # Download Grad-CAM Overlay

            overlay_image = Image.fromarray(
                (overlay * 255).astype(np.uint8)
            )

            overlay_buffer = BytesIO()
            overlay_image.save(overlay_buffer, format="PNG")
            overlay_buffer.seek(0)

            st.download_button(
                label="📥 Download Grad-CAM Overlay",
                data=overlay_buffer.getvalue(),
                file_name="gradcam_overlay.png",
                mime="image/png"
            )

            st.caption(
                "The heatmap highlights image regions influencing "
                "the model output. It is not medical evidence."
            )

            st.markdown("---")
            st.markdown("## 📊 Model Result")

            result_col, score_col = st.columns(2)

            with result_col:
                st.metric("Predicted Class", result)

            with score_col:
                st.metric("Raw Sigmoid Output", f"{score:.4f}")

            st.progress(
                float(class_output),
                text=f"Output for predicted class: {class_output:.1%}"
            )

            st.caption(
                "This output is not a medically validated probability "
                "or confidence score."
            )

            st.warning(
                "Educational prototype only. This result cannot "
                "diagnose or rule out skin cancer. Consult a "
                "qualified healthcare professional for assessment."
            )

            st.session_state.prediction_history.append({
                "Image": uploaded_file.name,
                "Prediction": result,
                "Model Output": f"{score:.4f}",
                "Date & Time": datetime.now().strftime(
                    "%d-%m-%Y %I:%M %p"
                ),
            })

    except Exception as error:
        st.error(f"Unable to process this image: {error}")
# ---------------- TRAINING GRAPHS ----------------
st.markdown("---")
st.markdown("## 📈 Model Training Performance")

accuracy_path = Path("model/accuracy.png")
loss_path = Path("model/loss.png")

graph1, graph2 = st.columns(2, gap="large")

with graph1:
    st.markdown("### Training vs Validation Accuracy")
    if accuracy_path.exists():
        st.image(str(accuracy_path), width="stretch")
    else:
        st.warning("Accuracy graph not found in the model folder.")

with graph2:
    st.markdown("### Training vs Validation Loss")
    if loss_path.exists():
        st.image(str(loss_path), width="stretch")
    else:
        st.warning("Loss graph not found in the model folder.")
       

    # ---------------- CONFUSION MATRIX ----------------
st.markdown("---")
st.markdown("## 🎯 Model Evaluation - Confusion Matrix")

confusion_matrix_path = Path("model/confusion_matrix.png")

if confusion_matrix_path.exists():
    st.image(
        str(confusion_matrix_path),
        caption="Actual vs Predicted Labels",
        width="stretch"
    )
else:
    st.warning("Confusion matrix image not found.")
st.markdown("---")
# ---------------- CLASSIFICATION REPORT ----------------

st.markdown("---")
st.markdown("## 📋 Class-wise Classification Report")

classification_data = pd.DataFrame({
    "Class": ["Benign", "Malignant"],
    "Precision": [0.95, 0.70],
    "Recall": [0.65, 0.96],
    "F1 Score": [0.77, 0.81],
    "Support": [360, 300]
})

st.dataframe(
    classification_data,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Classification report based on 660 test images."
)
#---------------- TEST EVALUATION METRICS ----------------
st.markdown("## 📊 Test Dataset Evaluation Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "79.24%")
col2.metric("Precision", "69.73%")
col3.metric("Recall", "96.00%")
col4.metric("F1 Score", "80.78%")
st.caption(
    "Results calculated 660 separate test images."
)
st.markdown("---")
# ---------------- PREDICTION SUMMARY ----------------
st.markdown("## 📊 Prediction Summary")

total_predictions = len(st.session_state.prediction_history)

benign_count = sum(
    1 for item in st.session_state.prediction_history
    if item["Prediction"] == "Benign class"
)

malignant_count = sum(
    1 for item in st.session_state.prediction_history
    if item["Prediction"] == "Malignant class"
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Predictions", total_predictions)
col2.metric("Benign Predictions", benign_count)
col3.metric("Malignant Predictions", malignant_count)
# ---------------- PREDICTION DISTRIBUTION ----------------
st.markdown("### 📈 Prediction Distribution")

if total_predictions > 0:

    chart_data = pd.DataFrame({
        "Prediction": ["Benign", "Malignant"],
        "Count": [benign_count, malignant_count]
    })

    st.plotly_chart(
        {
            "data": [{
                "labels": chart_data["Prediction"],
                "values": chart_data["Count"],
                "type": "pie",
                "hole": 0.4
            }],
            "layout": {
                "title": "Benign vs Malignant Predictions"
            }
        },
        use_container_width=True
    )

else:
    st.info("No predictions available to display the chart.")
    # ---------------- PDF REPORT FUNCTION ----------------

def generate_pdf_report(history):

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    pdf.setTitle("Skin Cancer Prediction Report")

    pdf.drawString(50, 800, "Skin Cancer Detection AI")
    pdf.drawString(50, 775, "Prediction History Report")
    pdf.drawString(50, 740, "Educational Project - Not a Medical Diagnosis")

    y = 690

    for index, item in enumerate(history, start=1):

        if y < 100:
            pdf.showPage()
            y = 800

        pdf.drawString(50, y, f"Prediction {index}")
        y -= 25

        pdf.drawString(60, y, f"Image: {item['Image']}")
        y -= 20

        pdf.drawString(60, y, f"Prediction: {item['Prediction']}")
        y -= 20

        pdf.drawString(60, y, f"Model Output: {item['Model Output']}")
        y -= 20

        pdf.drawString(60, y, f"Date: {item['Date & Time']}")
        y -= 35

    pdf.save()

    buffer.seek(0)
    return buffer.getvalue()
# ---------------- RECENT PREDICTION HISTORY ----------------

st.markdown("## 🕘 Recent Prediction History")

if st.session_state.prediction_history:

    st.dataframe(
        st.session_state.prediction_history,
        width="stretch",
        hide_index=True
    )

    report_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    csv_data = report_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Prediction Report",
        data=csv_data,
        file_name="skin_cancer_prediction_report.csv",
        mime="text/csv"
    )

    pdf_data = generate_pdf_report(
        st.session_state.prediction_history
    )

    st.download_button(
        label="📄 Download PDF Report",
        data=pdf_data,
        file_name="skin_cancer_prediction_report.pdf",
        mime="application/pdf"
    )

    if st.button("Clear History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info("No predictions yet. Upload an image and click Analyze Image.")

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    <strong>🔬 Skin Cancer Detection AI</strong><br>
    AI-Powered Image Classification | Academic Project<br>
    Educational use only — not a medical diagnosis.<br>
    © 2026 Skin Cancer Detection Project
</div>
""", unsafe_allow_html=True)