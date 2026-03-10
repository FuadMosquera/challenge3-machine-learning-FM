# Predicción de Churn de Clientes - Telecom X

## 1. Propósito del análisis

El objetivo principal de este proyecto es **predecir el churn (cancelación o evasión) de clientes** a partir de variables relevantes del negocio, utilizando técnicas básicas de **Machine Learning**.

A través de este análisis se busca identificar:

- Qué clientes tienen mayor probabilidad de cancelar el servicio.
- Qué variables influyen más en ese comportamiento.
- Qué perfiles de clientes requieren mayor seguimiento por parte de la empresa para mejorar la retención.

En términos de negocio, este proyecto permite transformar los datos históricos de clientes en información útil para la toma de decisiones, especialmente en estrategias de fidelización, servicio al cliente y prevención de cancelaciones.

---

## 2. Estructura del proyecto y organización de archivos

Una estructura recomendada para este proyecto es la siguiente:

```bash
telecomx-churn/
│
├── README.md
├── telecomx_churn.ipynb
├── telecomx_etl_limpio.csv
└── visualizaciones/
    ├── matriz_correlacion.png
    ├── boxplots_churn.png
    └── importancia_variables.png
```

### Descripción de los archivos

- **README.md**: documentación general del proyecto.
- **telecomx_churn.ipynb**: cuaderno principal con el análisis exploratorio, preparación de datos, entrenamiento de modelos y conclusiones.
- **telecomx_etl_limpio.csv**: conjunto de datos tratado y listo para usarse en el modelo.
- **visualizaciones/**: carpeta opcional para guardar gráficos generados durante el análisis.

> Nota: la carpeta `visualizaciones/` es opcional. Puede crearse si se desea exportar y conservar los gráficos del análisis.

---

## 3. Preparación de los datos

La preparación de los datos se realizó en varias etapas para asegurar que la información estuviera lista para entrenar modelos predictivos.

### 3.1 Clasificación de variables

Las variables del dataset se dividieron en dos grandes grupos:

#### Variables numéricas

- `tenure_months`
- `monthly_charges`
- `total_charges`
- `daily_charges`
- `churn_flag` (variable objetivo)

#### Variables categóricas

- `gender`
- `senior_citizen`
- `partner`
- `dependents`
- `phone_service`
- `multiple_lines`
- `internet_service`
- `online_security`
- `online_backup`
- `device_protection`
- `tech_support`
- `streaming_tv`
- `streaming_movies`
- `contract`
- `paperless_billing`
- `payment_method`
- `tenure_group`
- `churn`

### 3.2 Limpieza inicial

Antes de entrenar los modelos, se aplicaron algunos pasos básicos de limpieza:

- Se eliminaron las filas donde `churn_flag` estaba vacío, ya que no podían usarse en un problema supervisado.
- Se completaron los valores faltantes de `total_charges` con `0` en los casos necesarios.
- Se revisó la distribución de la variable objetivo para verificar si existía desbalance de clases.

### 3.3 Eliminación de columnas no relevantes

Se descartaron algunas columnas porque no aportaban valor predictivo o generaban redundancia:

- **`customer_id`**: es solo un identificador del cliente y no ayuda a generalizar patrones.
- **`churn`**: repite la información de `churn_flag` en formato texto.
- **`daily_charges`**: es una variable derivada de `monthly_charges`, por lo que aporta información repetida.
- **`tenure_group`**: resume una variable que ya existe de forma numérica (`tenure_months`) y con mayor detalle.

### 3.4 Codificación y normalización

Para poder aplicar Machine Learning fue necesario transformar algunas variables:

#### Codificación

Las variables categóricas se transformaron a formato numérico usando:

- **`pd.get_dummies()`**

Esto permitió convertir categorías como tipo de contrato, método de pago o servicio de internet en columnas binarias que el modelo puede interpretar.

#### Normalización / estandarización

Se aplicó **`StandardScaler`** sobre los datos para el modelo de **Regresión Logística**, ya que este algoritmo funciona mejor cuando las variables numéricas están en una escala comparable.

En el caso de **Random Forest**, este paso no era estrictamente necesario, pero se mantuvo la lógica de preparación separada para cada modelo.

### 3.5 Separación en entrenamiento y prueba

Los datos se separaron en dos conjuntos:

- **Entrenamiento (75%)**
- **Prueba (25%)**

La división se hizo con `train_test_split()` usando:

- `random_state=42` para reproducibilidad.
- `stratify=y` para conservar la proporción de churn en ambos conjuntos.

Esto permitió evaluar el rendimiento del modelo con datos no vistos previamente.

---

## 4. Justificación de las decisiones de modelización

Las decisiones tomadas durante la modelización buscaron un equilibrio entre simplicidad, interpretación y capacidad predictiva.

### Modelos utilizados

Se trabajó con dos modelos:

- **Regresión Logística**
- **Random Forest**

### ¿Por qué estos modelos?

#### Regresión Logística

Se eligió porque:

- Es uno de los modelos más fáciles de entender para una primera aproximación de clasificación.
- Permite interpretar el efecto de las variables sobre la probabilidad de churn.
- Funciona bien como línea base en problemas de clasificación binaria.

#### Random Forest

Se utilizó como modelo de comparación porque:

- Maneja relaciones no lineales.
- Permite calcular importancia de variables.
- Suele ofrecer buen rendimiento sin requerir demasiados ajustes.

### Manejo del desbalance de clases

La variable objetivo presenta desbalance, pero no extremo. Por esta razón:

- No se aplicó oversampling ni undersampling.
- Se utilizó `class_weight="balanced"` en los modelos para dar mayor atención a la clase minoritaria.

Esta decisión ayudó a mantener un flujo simple y fácil de explicar, apropiado para un proyecto de nivel inicial-intermedio.

---

## 5. Ejemplos de gráficos e insights del EDA

Durante el análisis exploratorio de datos (EDA) se generaron visualizaciones para entender mejor el comportamiento del churn.

### 5.1 Distribución de la variable objetivo

Se utilizó un gráfico de barras para observar cuántos clientes cancelaron y cuántos permanecieron.

**Insight:**
- La clase de no cancelación es mayoritaria.
- Existe desbalance de clases, aunque no tan severo como para requerir técnicas más complejas.

### 5.2 Matriz de correlación

Se construyó una matriz de correlación con las variables numéricas.

**Insights principales:**
- `tenure_months` presenta una relación negativa con `churn_flag`: a mayor antigüedad, menor probabilidad de cancelación.
- `monthly_charges` muestra relación positiva con churn: cargos mensuales más altos tienden a asociarse con mayor riesgo.
- `daily_charges` es redundante frente a `monthly_charges`.

### 5.3 Boxplots por churn

Se compararon variables numéricas entre clientes que cancelaron y los que no.

**Insights principales:**
- Los clientes con churn suelen tener menor antigüedad.
- También suelen presentar cargos mensuales más altos.
- El total acumulado de pagos tiende a ser menor en clientes que abandonan, probablemente porque permanecen menos tiempo.

### 5.4 Churn por variables categóricas

Se analizaron tasas promedio de churn por categorías como:

- `contract`
- `payment_method`
- `internet_service`
- `online_security`
- `tech_support`

**Insights principales:**
- Los contratos **mes a mes** concentran mayor riesgo de cancelación.
- El pago por **electronic check** aparece con alta tasa de churn.
- Los clientes sin **online security** ni **tech support** presentan más evasión.
- La baja antigüedad también es una señal importante de riesgo.

### 5.5 Importancia de variables

Se generaron gráficos de importancia de variables tanto para Regresión Logística como para Random Forest.

**Variables más relevantes:**
- `contract`
- `tenure_months`
- `monthly_charges`
- `total_charges`
- `payment_method`
- `internet_service`
- `online_security`
- `tech_support`

---

## 6. Principales conclusiones del análisis

A partir de los resultados obtenidos, se identificó que los clientes con mayor riesgo de churn suelen compartir varias características:

- Contrato **Month-to-month**.
- Menor antigüedad en la empresa.
- Cargos mensuales altos.
- Pago por **Electronic check**.
- Ausencia de servicios adicionales como **Online Security** y **Tech Support**.

### Perfil prioritario para la empresa

La empresa debería mantenerse más cerca de clientes con este perfil:

- Clientes nuevos.
- Contrato mensual.
- Factura mensual alta.
- Pocos servicios complementarios contratados.
- Mayor probabilidad estimada de cancelación según el modelo.

Esto puede ser útil para campañas de retención, acompañamiento comercial, mejoras de servicio y ofertas personalizadas.

---

## 7. Instrucciones para ejecutar el cuaderno

### 7.1 Bibliotecas necesarias

Instala las siguientes bibliotecas antes de ejecutar el notebook:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 7.2 Ubicación de los archivos

Asegúrate de que el archivo `telecomx_etl_limpio.csv` esté en la misma carpeta que el notebook `telecomx_churn.ipynb`.

Ejemplo:

```bash
telecomx-churn/
├── telecomx_churn.ipynb
├── telecomx_etl_limpio.csv
└── README.md
```

### 7.3 Ejecutar el notebook

Puedes abrir el cuaderno desde Jupyter Notebook, JupyterLab o Google Colab.

Si trabajas localmente:

```bash
jupyter notebook
```

Luego abre el archivo `telecomx_churn.ipynb` y ejecuta las celdas en orden.

### 7.4 Carga de datos

Dentro del notebook, los datos se cargan así:

```python
import pandas as pd

df = pd.read_csv("telecomx_etl_limpio.csv")
```

Si el archivo está en otra carpeta, deberás cambiar la ruta en `read_csv()`.

---

## 8. Posibles mejoras futuras

Como siguientes pasos, este proyecto podría ampliarse con:

- Ajuste de hiperparámetros.
- Validación cruzada.
- Prueba de otros modelos como XGBoost o Gradient Boosting.
- Uso de técnicas de balanceo como SMOTE.
- Construcción de un dashboard para seguimiento de clientes en riesgo.

---

## 9. Autor

Proyecto desarrollado como ejercicio de análisis de datos y Machine Learning enfocado en la predicción de churn de clientes.
