from utils import db_connect
engine = db_connect()

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

import warnings
warnings.filterwarnings("ignore")

# 1 CARGA DEL DATASET
url = "https://storage.googleapis.com/breathecode/project-files/bank-marketing-campaign-data.csv"

df = pd.read_csv(url, sep=";")

# 2 LIMPIEZA DE DATOS
features_to_drop = [
    "duration",     
    "loan",
    "day_of_week"
]

df_model = df.drop(columns=features_to_drop)

# 3 DEFINIR X e y
y = df_model["y"].map({"no": 0, "yes": 1})
X = df_model.drop(columns=["y"])

# 4 TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5 ONE HOT ENCODING
cat_features = X_train.select_dtypes(include=["object"]).columns

X_train = pd.get_dummies(X_train, columns=cat_features, drop_first=True)
X_test = pd.get_dummies(X_test, columns=cat_features, drop_first=True)

# Aseguramos mismas columnas en train y test
X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

# 6 ESCALAR VARIABLES NUMÉRICAS
num_features = X_train.select_dtypes(include=["int64", "float64"]).columns

scaler = StandardScaler()

X_train[num_features] = scaler.fit_transform(X_train[num_features])
X_test[num_features] = scaler.transform(X_test[num_features])


# 7 MODELO DE REGRESIÓN LOGÍSTICA
model = LogisticRegression(
    C=10,
    penalty="l2",
    solver="lbfgs",
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

# 8 PREDICCIONES
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 9 EVALUACIÓN DEL MODELO
print("\nResultados del modelo\n")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))