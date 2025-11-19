import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.activations import softmax
import tensorflow as tf
import pandas as pd

def softmax_v2(x):
    return softmax(x)

tf.keras.utils.get_custom_objects()["softmax_v2"] = softmax_v2

st.title("Analisadir de img")
st.write("Envie uma imagem .")

@st.cache_resource
def carregar_modelo(path):
    return load_model(path, compile=False)

modelo_selecionado = st.selectbox(
    "Escolha o modelo:",
    ["DNN", "CNN"]
)

if modelo_selecionado == "DNN":
    modelo = carregar_modelo("modelfinal_DNN_model.h5")
    entrada = "flatten"
else:
    modelo = carregar_modelo("model/final_CNN_model.h5")
    entrada = "cnn"

uploaded_file = st.file_uploader("Envie uma imagem (PNG ou JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    st.image(image, caption="Imagem carregada", use_column_width=True)

    img_resized = image.resize((28, 28))
    img_array = np.array(img_resized)

    if np.mean(img_array) > 180:
        img_array = 255 - img_array

    img_array = img_array.astype("float32") / 255.0

    if entrada == "flatten":
        img_array = img_array.reshape(1, 784)
    else:
        img_array = img_array.reshape(1, 28, 28, 1)

    if st.button("Classificar"):
        pred = modelo.predict(img_array)
        classe = np.argmax(pred)

        st.success(f"**Dígito previsto: {classe}**")

        df_pred = pd.DataFrame({"Probabilidade": pred[0]})
        st.bar_chart(df_pred)
