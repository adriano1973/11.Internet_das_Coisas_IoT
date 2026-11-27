# 🏭 PrediSense 4.0 — Monitoramento Preditivo Industrial (IoT + Big Data + IA)

Sistema de manutenção preditiva desenvolvido para monitoramento em tempo real de motores elétricos industriais. O projeto integra simulação de sensores IoT via mensageria assíncrona, armazenamento otimizado em Big Data (Apache Parquet) e classificação de anomalias com Inteligência Artificial (*Random Forest*).

---

## 🚀 Arquitetura e Funcionalidades

* **Camada de Big Data:** Geração e armazenamento de 50.000 registros históricos de telemetria (`temperatura`, `vibracao` e `corrente`) no formato colunar `.parquet`.
* **Camada IoT (Edge Simulation):** *Thread* em segundo plano simulando 3 motores (`MOTOR_01`, `MOTOR_02`, `MOTOR_03`) publicando pacotes JSON a cada 2 segundos em uma fila *thread-safe* (emulando um *Broker MQTT*).
* **Camada de Inteligência Artificial:** Modelo `RandomForestClassifier` treinado para classificar o estado operacional (`NORMAL` ou `ANOMALIA`) e calcular a probabilidade de risco de falha em tempo real.
* **Dashboard Interativo (Streamlit):**
  * **Monitoramento Ao Vivo:** Cards de status, alertas visuais, gráficos de séries temporais (Vibração, Temperatura, Corrente e Risco) e log de inferências.
  * **Métricas do Modelo:** Relatório de classificação (*Precision*, *Recall*, *F1-Score*), Matriz de Confusão e importância das variáveis.
  * **Base de Dados:** Visualização estatística e amostra dos 50.000 registros históricos.

---

## 🛠️ Pré-requisitos

* **Python 3.9** ou superior instalado.
* **Git** (opcional, para clonar o repositório).

---

## 📦 Instalação e Execução

Siga os passos abaixo no terminal para rodar o projeto localmente:

### 1. Clonar o repositório
```bash
git clone https://github.com
cd predisense-4.0
```

### 2. Criar e ativar um ambiente virtual (Opcional, mas recomendado)
* **Windows:**
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```
* **Linux / macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Instalar as dependências
```bash
pip install -r requirements.txt
```

### 4. Executar a aplicação
```bash
streamlit run app_completo.py
```

Após executar o comando, o painel abrirá automaticamente no seu navegador no endereço `http://localhost:8501`.

---

## 📁 Estrutura de Arquivos

* `app_completo.py`: Código-fonte principal contendo a geração de dados, treinamento do modelo, simulador IoT e interface Streamlit.
* `requirements.txt`: Dependências Python necessárias para executar o projeto.
* `data/historico_motores.parquet`: Dataset histórico gerado automaticamente na primeira execução.
* `models/modelo_preditivo.pkl`: Modelo de IA treinado e serializado automaticamente na primeira execução.

---

## 👤 Autor

* **Adriano Della Pace Santos** — Pós-Graduação / Disciplina (Internet das Coisas - IoT / Unisinos)
