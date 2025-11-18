````markdown
# XGBoost Binary Classification Project

Este repositorio contiene un experimento completo de clasificación binaria utilizando **XGBoost**.  
Incluye preprocesamiento, entrenamiento, evaluación del modelo y análisis detallado de métricas como **precision**, **recall**, **F1-score** y **matriz de confusión**.

---

## 📌 Objetivo

Entrenar y evaluar un modelo de clasificación binaria usando **XGBoost**, comparando cómo los hiperparámetros (en particular `max_depth`) afectan el rendimiento.

---

## 🚀 Modelo utilizado

```python
from xgboost import XGBClassifier

xgb_classifier = XGBClassifier(
    objective='binary:logistic',
    eval_metric='error',
    learning_rate=0.1,
    max_depth=10,
    n_estimators=10,
    use_label_encoder=False
)
````

---

## 📊 Métricas de evaluación

Las métricas principales se obtuvieron con:

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```

Resultado:

```
              precision    recall  f1-score   support
0                 0.71      0.97      0.82        99
1                 0.84      0.29      0.43        55

accuracy                           0.73       154
macro avg          0.78      0.63      0.63       154
weighted avg       0.76      0.73      0.68       154
```

### 🔎 Interpretación

* **Clase 0:** excelente recall (0.97), el modelo detecta casi todos los casos reales de la clase 0.
* **Clase 1:** recall bajo (0.29), lo que indica muchos falsos negativos.
* **Precision clase 1 (0.84):** cuando el modelo predice “1”, casi siempre acierta.
* **Accuracy total (0.73):** aceptable, pero poco representativo dado el desbalance entre clases.
* **F1-score de clase 1 (0.43):** indica un fuerte desequilibrio entre precision y recall.

---

## 🔢 Matriz de confusión

La matriz se generó con:

```python
from sklearn.metrics import confusion_matrix
confusion_matrix(y_test, y_pred)
```

Interpretación general:

* **True Negatives (TN):** predijo 0 cuando realmente era 0
* **False Positives (FP):** predijo 1 cuando era 0
* **False Negatives (FN):** predijo 0 cuando era 1
* **True Positives (TP):** predijo 1 cuando era 1

El modelo favorece la clase 0, sacrificando recall en la clase 1.

---

## 🧪 Experimentos con `max_depth`

### `max_depth = 1`

* accuracy ≈ 0.72
* f1 clase 1 ≈ 0.69
* Modelo simple, bajo sobreajuste.

### `max_depth = 10`

* accuracy ≈ 0.73
* f1 clase 1 ≈ 0.72
* Mejor rendimiento general, pero potencial riesgo de sobreajuste.
* Recall de clase 1 mejoró de manera moderada.

---

## 🧠 Conceptos clave utilizados

### **Precision**

De todas las predicciones positivas, ¿cuántas fueron correctas?

### **Recall**

De todos los positivos reales, ¿cuántos fueron detectados?

### **F1-score**

Media armónica entre precision y recall.
Útil en datasets desbalanceados.

### **Support**

Cantidad de instancias reales por clase.

---

## 🔧 Próximos pasos

* Ajustar hiperparámetros con GridSearch o RandomizedSearch.
* Probar `scale_pos_weight` para mejorar recall en la clase 1.
* Evaluación con ROC–AUC y ajuste del umbral de decisión.
* Aumentar `n_estimators` y disminuir `learning_rate`.

---

## 📜 Licencia

Este proyecto está disponible bajo la licencia MIT.
---
