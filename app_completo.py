import os
import time
import json
import random
import threading
import queue
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(page_title="PrediSense 4.0 - IoT & IA", layout="wide")

# streamlit run app_completo.py

# --- ETAPA 1: GARANTIR QUE O DATASET (BIG DATA) E A IA EXISTAM ---
@st.cache_resource
def preparar_bigdata_e_ia():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    np.random.seed(42)
    n_normal, n_falha = 42500, 7500

    df = pd.DataFrame({
        "temperatura": np.concatenate([
            np.random.normal(60, 3, n_normal),
            np.random.normal(82, 6, n_falha),
        ]),
        "vibracao": np.concatenate([
            np.random.normal(1.8, 0.4, n_normal),
            np.random.normal(5.2, 1.1, n_falha),
        ]),
        "corrente": np.concatenate([
            np.random.normal(13.0, 0.5, n_normal),
            np.random.normal(16.5, 1.2, n_falha),
        ]),
        "status_falha": np.concatenate(
            [np.zeros(n_normal), np.ones(n_falha)]
        ),
    }).sample(frac=1).reset_index(drop=True)

    df.to_parquet("data/historico_motores.parquet", index=False)

    X = df[["temperatura", "vibracao", "corrente"]]
    y = df["status_falha"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    joblib.dump(modelo, "models/modelo_preditivo.pkl")

    y_pred = modelo.predict(X_test)
    relatorio = classification_report(
        y_test, y_pred, target_names=["Normal", "Anomalia"]
    )
    matriz = confusion_matrix(y_test, y_pred)

    # Agora também retorna o DataFrame histórico (df)
    return modelo, relatorio, matriz, df


modelo, relatorio_ia, matriz_ia, df_historico_bd = preparar_bigdata_e_ia()


# --- ETAPA 2: SIMULADOR DE SENSORES IOT EM SEGUNDO PLANO ---
def simulador_sensores_iot(q):
    motores = ["MOTOR_01", "MOTOR_02", "MOTOR_03"]
    ciclo = 0

    while True:
        ciclo += 1
        falha_m2 = 8 <= (ciclo % 15) <= 13

        for m in motores:
            if m == "MOTOR_02" and falha_m2:
                pacote = {
                    "motor_id": m,
                    "temperatura": round(random.uniform(79.0, 91.0), 2),
                    "vibracao": round(random.uniform(4.8, 6.9), 2),
                    "corrente": round(random.uniform(15.8, 18.5), 2),
                    "timestamp": time.strftime("%H:%M:%S"),
                }
            else:
                pacote = {
                    "motor_id": m,
                    "temperatura": round(random.uniform(57.0, 64.0), 2),
                    "vibracao": round(random.uniform(1.2, 2.3), 2),
                    "corrente": round(random.uniform(12.2, 13.8), 2),
                    "timestamp": time.strftime("%H:%M:%S"),
                }
            q.put(json.dumps(pacote))

        time.sleep(2)


if "fila_mqtt" not in st.session_state:
    st.session_state.fila_mqtt = queue.Queue()
    st.session_state.historico = []
    t = threading.Thread(
        target=simulador_sensores_iot,
        args=(st.session_state.fila_mqtt,),
        daemon=True,
    )
    t.start()


# --- ETAPA 3: INTERFACE VISUAL E INFERÊNCIA DA IA ---
st.title(
    "🏭 PrediSense 4.0 | Monitoramento Preditivo Industrial (IoT + Big Data + IA)"
)

aba1, aba2, aba3 = st.tabs([
    "📡 Monitoramento Ao Vivo (Dashboard)",
    "📊 Métricas do Modelo de IA",
    "💾 Base de Dados (Big Data)",
])

with aba3:
    st.subheader("Dataset Histórico de Treinamento (50.000 Registros)")
    st.caption("Arquivo armazenado em: `data/historico_motores.parquet`")

    # Resumo rápido da base
    c1, c2, c3 = st.columns(3)
    c1.metric("Total de Registros", f"{len(df_historico_bd):,}".replace(",", "."))
    c2.metric("Operação Normal (0)", f"{int((df_historico_bd['status_falha'] == 0).sum()):,}".replace(",", "."))
    c3.metric("Anomalias / Falhas (1)", f"{int((df_historico_bd['status_falha'] == 1).sum()):,}".replace(",", "."))

    st.write("**Resumo Estatístico (Média, Desvio Padrão, Mínimo e Máximo):**")
    st.dataframe(df_historico_bd.describe().round(2), use_container_width=True)

    st.write("**Amostra dos Dados Históricos (Primeiros 500 registros):**")
    st.dataframe(df_historico_bd.head(500), use_container_width=True)

with aba2:
    st.subheader("Resultados da Validação (50.000 registros históricos)")
    st.text(relatorio_ia)
    st.write("**Matriz de Confusão:**")
    st.write(matriz_ia)

    st.divider()
    st.subheader("🧠 Importância das Variáveis na Decisão da IA")
    importancias = pd.DataFrame({
        "Sensor": ["Temperatura", "Vibração", "Corrente"],
        "Importância (%)": modelo.feature_importances_ * 100,
    }).set_index("Sensor")
    st.bar_chart(importancias)

with aba1:
    while not st.session_state.fila_mqtt.empty():
        dado = json.loads(st.session_state.fila_mqtt.get())
        df_in = pd.DataFrame(
            [[dado["temperatura"], dado["vibracao"], dado["corrente"]]],
            columns=["temperatura", "vibracao", "corrente"],
        )

        pred = modelo.predict(df_in).item()
        prob = modelo.predict_proba(df_in)[:, 1].item() * 100

        dado["predicao_ia"] = "ANOMALIA" if pred == 1 else "NORMAL"
        dado["risco_%"] = round(float(prob), 1)

        st.session_state.historico.append(dado)

    st.session_state.historico = st.session_state.historico[-90:]

    if len(st.session_state.historico) == 0:
        st.warning("Iniciando sensores IoT...")
    else:
        df = pd.DataFrame(st.session_state.historico)
        ultimos = df.groupby("motor_id").last().reset_index()

        cols = st.columns(3)
        for idx, row in ultimos.iterrows():
            with cols[idx % 3]:
                if row["predicao_ia"] == "ANOMALIA":
                    st.error(
                        f"🚨 **{row['motor_id']} - ANOMALIA ({row['risco_%']}%)**"
                    )
                else:
                    st.success(
                        f"✅ **{row['motor_id']} - NORMAL ({row['risco_%']}%)**"
                    )
                st.metric("Temperatura", f"{row['temperatura']} °C")
                st.metric("Vibração", f"{row['vibracao']} mm/s")
                st.metric("Corrente", f"{row['corrente']} A")

        st.divider()
        st.subheader("📈 Telemetria dos Sensores em Tempo Real")

        graf_col1, graf_col2 = st.columns(2)
        with graf_col1:
            st.markdown("**Vibração (mm/s)**")
            df_vib = df.pivot_table(
                index="timestamp", columns="motor_id", values="vibracao"
            )
            st.line_chart(df_vib)

        with graf_col2:
            st.markdown("**Temperatura (°C)**")
            df_temp = df.pivot_table(
                index="timestamp", columns="motor_id", values="temperatura"
            )
            st.line_chart(df_temp)

        graf_col3, graf_col4 = st.columns(2)
        with graf_col3:
            st.markdown("**Corrente Elétrica (A)**")
            df_corr = df.pivot_table(
                index="timestamp", columns="motor_id", values="corrente"
            )
            st.line_chart(df_corr)

        with graf_col4:
            st.markdown("**Probabilidade de Anomalia - IA (%)**")
            df_risco = df.pivot_table(
                index="timestamp", columns="motor_id", values="risco_%"
            )
            st.area_chart(df_risco)

        st.divider()
        st.subheader("📋 Log de Telemetria & Inferências da IA")
        st.dataframe(df.iloc[::-1].head(10), use_container_width=True)

# Atualiza a tela automaticamente a cada 2 segundos
time.sleep(2)
st.rerun()
