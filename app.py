import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# setting halaman
st.set_page_config(
    page_title="Deteksi Api YOLOv8",
    page_icon="🔥"
)

st.title("Aplikasi Deteksi Api Menggunakan YOLOv8")
st.write("Upload gambar untuk mendeteksi Api")

# load model
@st.cache_resource
def load_model():
    return YOLO("model/best.pt")  # ⬅️ pakai model kamu

model = load_model()

# upload gambar
uploaded_file = st.file_uploader(
    "Upload gambar di sini...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Original", use_container_width=True)

    if st.button("Mulai Deteksi"):
        with st.spinner("AI sedang mendeteksi..."):
            
            # convert ke numpy
            img_array = np.array(image)

            # prediksi
            results = model(img_array, conf=0.5)

            # hasil gambar
            res_image = results[0].plot()

            st.image(res_image, caption="Hasil Deteksi Api", use_container_width=True)
            st.success("Deteksi Selesai!")