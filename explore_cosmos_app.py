# explore_cosmos_app.py

import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import tensorflow as tf
import tensorflow_datasets as tfds

st.set_page_config(
    page_title="Exploring the Cosmos 🌌",
    page_icon="🚀",
    layout="wide",
)

st.title("Exploring the Cosmos 🚀")
st.markdown("A **data science journey** through Asteroids, Exoplanets, and Galaxies!")

# -----------------------
# Sidebar Navigation
# -----------------------
task = st.sidebar.selectbox(
    "Select Analysis",
    ["Asteroid Hazard Analysis", "Exoplanet Prediction", "Galaxy Classification"]
)

# -----------------------
# 1) ASTEROID HAZARD ANALYSIS
# -----------------------
if task == "Asteroid Hazard Analysis":
    st.header("Asteroid Hazard Analysis ☄️")

    asteroid_url = "https://www.opendatabay.com/data/ai-ml/22251ffd-433a-4779-97ba-d25c6ad6ce63"
    csv_path = "asteroid_data.csv"

    if not pd.io.common.file_exists(csv_path):
        r = requests.get(asteroid_url)
        with open(csv_path, "wb") as f:
            f.write(r.content)

    df_ast = pd.read_csv(csv_path).dropna()
    st.subheader("Dataset Preview")
    st.dataframe(df_ast.head(10))

    target = "is_hazardous"
    X = df_ast.drop(columns=[target])
    y = df_ast[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    st.success(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Feature Importance")
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": clf.feature_importances_
    }).sort_values(by="importance", ascending=False)
    fig = px.bar(importance, x="feature", y="importance", color="importance", title="Asteroid Feature Importance")
    st.plotly_chart(fig)

# -----------------------
# 2) EXOPLANET PREDICTION
# -----------------------
elif task == "Exoplanet Prediction":
    st.header("Exoplanet Prediction 🪐")

    exo_url = "https://raw.githubusercontent.com/JamesMcGuigan/dataset-kepler/master/data/kepler_koi.csv"
    exo_path = "kepler_koi.csv"

    if not pd.io.common.file_exists(exo_path):
        r = requests.get(exo_url)
        with open(exo_path, "wb") as f:
            f.write(r.content)

    df_exo = pd.read_csv(exo_path).dropna()
    st.subheader("Dataset Preview")
    st.dataframe(df_exo.head(10))

    target = "koi_disposition"
    df_exo["target"] = LabelEncoder().fit_transform(df_exo[target])
    X = df_exo.drop(columns=[target, "target"])
    y = df_exo["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    st.success(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Label Distribution")
    fig = px.histogram(df_exo, x=target, color=target, title="Exoplanet Label Distribution")
    st.plotly_chart(fig)

# -----------------------
# 3) GALAXY CLASSIFICATION
# -----------------------
elif task == "Galaxy Classification":
    st.header("Galaxy Classification 🌌")

    st.info("Using Galaxy Zoo Challenge Dataset (Images)")

    ds_train, ds_test = tfds.load("galaxy_zoo_challenge", split=['train', 'test'], as_supervised=True)

    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.image.resize(image, (64, 64))
        return image, label

    ds_train = ds_train.map(preprocess).batch(32)
    ds_test = ds_test.map(preprocess).batch(32)

    st.subheader("Training CNN Model... (small demo)")
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax') # 10 galaxy classes
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    history = model.fit(ds_train, epochs=3, validation_data=ds_test)

    st.subheader("Training Accuracy Plot")
    fig, ax = plt.subplots()
    ax.plot(history.history['accuracy'], label='train acc', color='cyan')
    ax.plot(history.history['val_accuracy'], label='val acc', color='magenta')
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")
    ax.set_title("CNN Training Accuracy")
    ax.legend()
    st.pyplot(fig)

    st.success("Galaxy CNN model trained! Test accuracy available in plot above.")
