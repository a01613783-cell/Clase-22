import numpy as np
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.write(''' # Predicción de Eficiencia Energética Eólica (ODS 7) ''')
st.image(
    "turbina.png",
    caption="Generación de energía limpia y asequible mediante turbinas eólicas (ODS 7)."
)

st.header('Datos de evaluación de la turbina')

def user_input_features():
    Velocidad_Viento_ms = st.number_input(
        'Velocidad del viento (m/s):',
        min_value=0.0, max_value=40.0, value=14.0, step=0.1
    )
    Temperatura_Ambiente_C = st.number_input(
        'Temperatura ambiente (°C):',
        min_value=-20.0, max_value=55.0, value=18.0, step=0.1
    )
    Presion_Atmosferica_hPa = st.number_input(
        'Presión atmosférica (hPa):',
        min_value=900.0, max_value=1100.0, value=1005.0, step=0.5
    )

    user_input_data = {
        'Velocidad_Viento_ms': Velocidad_Viento_ms,
        'Temperatura_Ambiente_C': Temperatura_Ambiente_C,
        'Presion_Atmosferica_hPa': Presion_Atmosferica_hPa
    }

    features = pd.DataFrame(user_input_data, index=[0])
    return features

df_input = user_input_features()

# Cargar dataset limpio (o limpiar al vuelo desde Energia_eolica_ODS7.csv)
eolica = pd.read_csv('Energia_eolica_Limpio.csv', encoding='utf-8')
X = eolica[['Velocidad_Viento_ms', 'Temperatura_Ambiente_C', 'Presion_Atmosferica_hPa']]
y = eolica['Eficiencia_Energetica_kWh']

modelo = LinearRegression()
modelo.fit(X, y)

prediccion = modelo.predict(df_input)[0]

st.subheader('Eficiencia energética esperada')
st.write(f'**{prediccion:.2f} kWh**')
