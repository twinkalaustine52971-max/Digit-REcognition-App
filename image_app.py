import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Digit Recognition", page_icon="🔢")

st.title("Digit Recognition using CNN (MNIST)")
st.write("Upload an image of a handwritten digit.")

# Load model
try:
    model = tf.keras.models.load_model("mnist_cnn.h5")
except Exception as e:
    st.error(f"Model could not be loaded.\n\n{e}")
    st.stop()

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    # Invert image
    image = ImageOps.invert(image)

    # Resize
    image = image.resize((28, 28))

    # Display
    st.image(image, caption="Processed Image", width=150)

    # Convert to array
    img_array = np.array(image).astype("float32") / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    with st.spinner("Predicting..."):
        prediction = model.predict(img_array)

    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Predicted Digit: **{predicted_digit}**")
    st.write(f"Confidence: **{confidence:.2f}%**")
