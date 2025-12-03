import streamlit as st
import pandas as pd
import joblib
import io

st.title("Dashboard de Predicciones Mejorado")

# Cargar modelo y datos
modelo = joblib.load("modelo_final.joblib")
data = pd.read_csv("inferencia.csv")

# Predicciones
data["Predicción"] = modelo.predict(data[["Variable_X"]])

st.subheader("Datos originales")
st.dataframe(data)

# Filtros
valor_min = float(data["Variable_X"].min())
valor_max = float(data["Variable_X"].max())
rango = st.slider("Filtrar por rango de Variable_X", valor_min, valor_max, (valor_min, valor_max))

# Filtrar datos
data_filtrada = data[(data["Variable_X"] >= rango[0]) & (data["Variable_X"] <= rango[1])]

# Mostrar tabla filtrada
st.subheader("Datos filtrados")
st.dataframe(data_filtrada)

# Botón para descargar datos filtrados
csv = data_filtrada.to_csv(index=False)
buffer = io.BytesIO(csv.encode())
st.download_button(label="Descargar datos filtrados", data=buffer, file_name="datos_filtrados.csv", mime="text/csv")

# Gráficos
st.subheader("Gráfico de línea")
st.line_chart(data_filtrada.set_index("Variable_X")["Predicción"])

st.subheader("Histograma de predicciones")
st.bar_chart(data_filtrada["Predicción"])

st.subheader("Gráfico de dispersión")
st.scatter_chart(data_filtrada)

# Estadísticas
opcion = st.selectbox("Ver estadísticas", ["Media", "Máximo", "Mínimo"])
if opcion == "Media":
    st.write("Media de predicciones:", data_filtrada["Predicción"].mean())
elif opcion == "Máximo":
    st.write("Máximo de predicciones:", data_filtrada["Predicción"].max())
else:
    st.write("Mínimo de predicciones:", data_filtrada["Predicción"].min())
