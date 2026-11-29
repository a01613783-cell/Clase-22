import streamlit as st
import pandas as pd
import joblib

modelo = joblib.load('modelo_temperatura_mx.pkl')
columnas = joblib.load('columnas_modelo.pkl')

st.title("Predicción de Temperatura en Ciudades de México")
st.write("Modelo de Regresión Lineal Múltiple para estimar la temperatura promedio mensual.")

st.image(
    "temp.png",
    caption="Clima y ciudades de México",
    use_container_width=True
)

st.subheader("Ingresa los datos para la predicción")

ciudad = st.selectbox("Selecciona la ciudad:", ["Acapulco", "Acuña", "Aguascalientes"])

meses = {
    "Enero": 1, "Febrero": 2, "Marzo": 3, "Abril": 4,
    "Mayo": 5, "Junio": 6, "Julio": 7, "Agosto": 8,
    "Septiembre": 9, "Octubre": 10, "Noviembre": 11, "Diciembre": 12
}
mes_nombre = st.selectbox("Selecciona el mes:", list(meses.keys()))
mes_numero = meses[mes_nombre]

anio = st.number_input("Ingresa el año:", min_value=1840, max_value=2100, value=2026, step=1)

if st.button("Predecir Temperatura"):
    entrada = pd.DataFrame(0, index=[0], columns=columnas)
    entrada['Year'] = anio
    entrada['Month'] = mes_numero

    col_ciudad = f"City_{ciudad}"
    if col_ciudad in entrada.columns:
        entrada[col_ciudad] = 1

    prediccion = modelo.predict(entrada)[0]

    st.success(f"La temperatura promedio esperada para **{ciudad}** en **{mes_nombre} de {anio}** es de **{prediccion:.2f} °C**.")
