# Proyecto Final - Introducción a Deep Learning

Implementación en **PyTorch** de cuatro arquitecturas de redes neuronales profundas aplicadas a problemas reales: un MLP para datos tabulares, una CNN para visión computacional, una LSTM para series de tiempo y, como puntos extra, un Transformer para procesamiento de lenguaje natural.

**Estudiante:** _[Tu nombre aquí]_

## Contenido

| Notebook | Arquitectura | Dataset | Tarea |
|---|---|---|---|
| [01_MLP.ipynb](01_MLP.ipynb) | Multi-Layer Perceptron | Wine Quality (UCI) | Clasificación (3 clases) |
| [02_CNN.ipynb](02_CNN.ipynb) | Convolutional Neural Network | GTSRB | Clasificación de imágenes (43 clases) |
| [03_RNN.ipynb](03_RNN.ipynb) | LSTM | Jena Climate | Regresión de series de tiempo |
| [04_Transformer.ipynb](04_Transformer.ipynb) | Transformer encoder (extra) | IMDB Reviews | Análisis de sentimientos |

## Datasets

1. **[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)** — ~6,500 vinos portugueses (tintos y blancos) con 11 propiedades fisicoquímicas y una calificación de calidad de 0 a 10. La calificación se agrupó en 3 clases: Baja (≤5), Media (6) y Alta (≥7). Tiene clases desbalanceadas y filas duplicadas.
2. **[GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html)** — más de 50,000 fotografías reales de 43 tipos de señales de tráfico alemanas, con tamaños variables, mala iluminación, desenfoque y desbalanceo de clases.
3. **[Jena Climate](https://www.bgc-jena.mpg.de/wetter/)** — 8 años (2009-2016) de mediciones meteorológicas cada 10 minutos (temperatura, presión, humedad, viento, etc.) de la estación del Instituto Max Planck en Jena, Alemania.
4. **[IMDB Large Movie Review](https://huggingface.co/datasets/stanfordnlp/imdb)** — 50,000 reseñas de películas en inglés etiquetadas como positivas o negativas.

Todos los datasets se descargan automáticamente al ejecutar cada notebook.

## Modelos

### 1. MLP — Calidad de vino
- 12 features estandarizadas → 128 → 64 → 32 → 3 clases
- ReLU, BatchNorm, Dropout (0.3)
- CrossEntropyLoss con pesos por clase, Adam (lr 1e-3)
- Baseline de comparación: regresión logística

### 2. CNN — Señales de tráfico
- Imágenes redimensionadas a 32×32, data augmentation (rotación, traslación, brillo/contraste)
- 3 bloques convolucionales (32, 64, 128 filtros) con BatchNorm, MaxPool y Dropout
- Clasificador: Linear(2048, 256) → Linear(256, 43)
- Adam (lr 1e-3) con ReduceLROnPlateau

### 3. LSTM — Predicción de temperatura
- Entrada: ventana de 72 horas × 11 features (7 variables meteorológicas + 4 features cíclicas de hora/día del año)
- Salida: temperatura dentro de 24 horas
- LSTM de 2 capas (64 unidades) → Linear(64, 1)
- MSELoss, Adam (lr 1e-3), gradient clipping
- Baseline de comparación: persistencia (temperatura actual)

### 4. Transformer — Sentimiento de reseñas (puntos extra)
- Tokenizador a nivel de palabra, vocabulario de 20,000, secuencias de 256 tokens
- Embeddings de token + posición (d_model = 128)
- 2 capas TransformerEncoder (4 cabezas de atención, feed-forward 256) con máscara de padding
- Mean pooling → Linear(128, 2)
- AdamW (lr 3e-4), entrenado **desde cero** (sin pesos pre-entrenados)

## Resultados

> Completar con los valores obtenidos al ejecutar los notebooks.

| Modelo | Métrica principal (test) | Baseline |
|---|---|---|
| MLP | Accuracy: — / F1 macro: — | Regresión logística: — |
| CNN | Accuracy: — / F1 macro: — | — |
| LSTM | MAE: — °C / RMSE: — °C | Persistencia MAE: — °C |
| Transformer | Accuracy: — / F1: — | — |

## Instalación y Ejecución

### Google Colab (recomendado)
1. Abrir el notebook en Colab: `Archivo → Abrir notebook → GitHub` y pegar la URL de este repositorio.
2. Activar GPU: `Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU`.
3. Ejecutar todas las celdas (`Entorno de ejecución → Ejecutar todas`).

### Local
```bash
git clone https://github.com/Sirk02/PDDS-IAML-Proyecto-Final.git
cd PDDS-IAML-Proyecto-Final
pip install -r requirements.txt
jupyter notebook
```

Los datos se guardan en `data/` y los mejores modelos en `checkpoints/`.

## Conclusiones y Aprendizajes

- **Cada arquitectura se adapta a un tipo de dato:** el MLP funciona sobre features tabulares, la CNN aprovecha la estructura espacial de las imágenes, la LSTM la dependencia temporal y el Transformer relaciona palabras lejanas mediante atención.
- **El preprocesamiento es tan importante como el modelo:** eliminar duplicados, normalizar con estadísticas solo de train, corregir errores de medición y dividir las series de tiempo cronológicamente evita resultados engañosos.
- **Comparar contra un baseline** da contexto a las métricas: un modelo complejo solo vale la pena si supera a uno simple.
- **Monitorear el overfitting** con las curvas de validación y guardar el mejor checkpoint fue clave, especialmente en el Transformer, que sobreajusta en pocas épocas.
- **Análisis de errores:** los modelos fallan principalmente en casos ambiguos (clases adyacentes de calidad, límites de velocidad parecidos, cambios bruscos de clima, reseñas sarcásticas o mixtas).
