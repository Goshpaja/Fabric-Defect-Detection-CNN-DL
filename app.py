
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# ---------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Fabric Defect Detection",
    page_icon="🧵",
    layout="centered"
)

# ---------------------------------------
# 2. CUSTOM CSS
# ---------------------------------------

st.markdown("""
<style>
.main-title {
    text-align: center;
    color: #2563eb;
    font-size: 35px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------
# 3. APPLICATION HEADER
# ---------------------------------------

st.markdown(
    '<div class="main-title">🧵 Fabric Defect Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">CNN-Based Fabric Quality Inspection</div>',
    unsafe_allow_html=True
)

st.divider()

st.write("""
Welcome to the Fabric Defect Detection System.

This application uses a trained Convolutional Neural Network (CNN)
to classify fabric images into:

- No Defect
- Defect
""")

# ---------------------------------------
# 4. LOAD TRAINED CNN MODEL
# ---------------------------------------

@st.cache_resource
def load_cnn_model():

    model = tf.keras.models.load_model(
        "fabric_cnn_final_model.keras"
    )

    return model


try:
    model = load_cnn_model()
    st.success("CNN Model loaded successfully!")

except Exception as e:
    st.error("Unable to load the CNN model.")
    st.error(str(e))
    st.stop()

# ---------------------------------------
# 5. IMAGE UPLOAD
# ---------------------------------------

st.subheader("📤 Upload Fabric Image")

uploaded_file = st.file_uploader(
    "Choose a fabric image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------------
# 6. IMAGE PREVIEW
# ---------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Fabric Image",
        use_container_width=True
    )

    st.divider()

    # -----------------------------------
    # 7. PREDICTION BUTTON
    # -----------------------------------

    if st.button(
        "🔍 Detect Fabric Defect",
        use_container_width=True
    ):

        with st.spinner("Analysing fabric image..."):

            # Resize image
            resized_image = image.resize((128, 128))

            # Convert to NumPy array
            image_array = np.array(
                resized_image
            ).astype("float32")

            # Normalize image
            image_array = image_array / 255.0

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # CNN prediction
            prediction = model.predict(
                image_array,
                verbose=0
            )

            defect_probability = float(
                prediction[0][0]
            )

            # --------------------------------
            # 8. DISPLAY PREDICTION
            # --------------------------------

            st.subheader("📊 Classification Result")

            st.metric(
                "Defect Probability",
                f"{defect_probability * 100:.2f}%"
            )

            st.progress(defect_probability)

            if defect_probability >= 0.5:

                st.error(
                    "⚠️ DEFECT DETECTED"
                )

                st.write(
                    "The CNN model predicts that the uploaded "
                    "fabric image contains a defect."
                )

            else:

                st.success(
                    "✅ NO DEFECT DETECTED"
                )

                st.write(
                    "The CNN model predicts that the uploaded "
                    "fabric image does not contain a defect."
                )

            st.caption(
                "Prediction generated using the trained CNN Model 4."
            )

# ---------------------------------------
# 9. FOOTER
# ---------------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; color:gray;">
    Fabric Defect Detection Using CNN<br>
    Deep Learning Project
</div>
""", unsafe_allow_html=True)
