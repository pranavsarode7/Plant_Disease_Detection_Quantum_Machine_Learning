import streamlit as st
import tensorflow as tf
import numpy as np
import time

# -------------------------------------
# 🔍 Model Prediction Function
# -------------------------------------
def model_prediction(test_image):
    model = tf.keras.models.load_model("trained_plant_disease_model.keras")
    image = tf.keras.preprocessing.image.load_img(test_image, target_size=(128,128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])
    predictions = model.predict(input_arr)
    return np.argmax(predictions)

# ------------------------------------------------
# ⚡ GPU/CPU REAL MODEL PREDICTION TIME CHECK
# ------------------------------------------------
def measure_prediction_time(test_image, device_name):
    model = tf.keras.models.load_model("trained_plant_disease_model.keras")

    image = tf.keras.preprocessing.image.load_img(test_image, target_size=(128,128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])

    with tf.device(device_name):
        start = time.time()
        _ = model.predict(input_arr)
        end = time.time()

    return end - start


# -------------------------------------
# 🧭 Sidebar Navigation
# -------------------------------------
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page",["Home","About","Disease Recognition"])


# -------------------------------------
# 🏠 HOME PAGE
# -------------------------------------
if app_mode == "Home":
    st.header("PLANT DISEASE RECOGNITION SYSTEM")
    image_path = "home_page.jpeg"
    st.image(image_path, use_column_width=True)

    st.markdown("""
    Welcome to the Plant Disease Recognition System! 🌿🔍  
    Upload an image of a leaf, and our model will predict the disease.
    """)


# -------------------------------------
# ℹ ABOUT PAGE
# -------------------------------------
elif app_mode == "About":
    st.header("About Project")
    st.markdown("""
    #### Dataset Description  
    This dataset contains **87,000+ images** of healthy and diseased plant leaves  
    across **38 different categories**.

    - 70,295 images → Training  
    - 17,572 images → Validation  
    - 33 images → Testing  

    The model is trained on a **CNN architecture** with TensorFlow.
    """)


# -------------------------------------
# 🔬 DISEASE RECOGNITION PAGE
# -------------------------------------
elif app_mode == "Disease Recognition":
    st.header("Disease Recognition")

    test_image = st.file_uploader("Choose an Image:")

    if test_image and st.button("Show Image"):
        st.image(test_image, use_column_width=True)

    # -------------------------------------
    # ⚡ GPU vs CPU Performance Test
    # -------------------------------------
    st.subheader("⚡ Model Prediction Speed (CPU vs GPU)")

    # Show available devices
    st.write("**Available Devices:**")
    st.code(str(tf.config.list_physical_devices()))

    if test_image and st.button("Test Prediction Speed"):
        with st.spinner("Benchmarking model…"):

            # CPU TIME
            cpu_time = measure_prediction_time(test_image, "/CPU:0")
            st.success(f"🧠 CPU Prediction Time: {cpu_time:.4f} seconds")

            # GPU TIME
            gpus = tf.config.list_physical_devices("GPU")
            if gpus:
                gpu_time = measure_prediction_time(test_image, "/GPU:0")
                st.success(f"🚀 GPU Prediction Time: {gpu_time:.4f} seconds")

                # Calculate speedup
                speedup = cpu_time / gpu_time
                st.info(f"🔥 GPU is approx **{speedup:.1f}× faster** than CPU")
            else:
                st.error("⚠ No GPU Detected. Prediction speed tested only on CPU.")

        st.markdown("---")

    # -------------------------------------
    # 🔍 DISEASE PREDICTION
    # -------------------------------------
    if test_image and st.button("Predict Disease"):
        st.snow()
        st.write("Prediction Results:")

        result_index = model_prediction(test_image)

        # Class Labels
        class_name = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
            'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
            'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 
            'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 
            'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
            'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
            'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 
            'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
            'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 
            'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 
            'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 
            'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
            'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
            'Tomato___healthy']

        st.success(f"🌿 Model Prediction: **{class_name[result_index]}**")
