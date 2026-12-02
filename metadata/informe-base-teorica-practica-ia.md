# Fundamentos Teóricos y Metodología Práctica para el Proyecto Final de Inteligencia Artificial: Pipeline de Clasificación, PCA, Clustering y Metaheurísticas

La construcción de un proyecto riguroso en Inteligencia Artificial requiere articular una base matemática sólida con un flujo de trabajo práctico reproducible. Este documento presenta la fundamentación teórica integral y la guía metodológica paso a paso para ejecutar el proyecto final de investigación, tomando como referencia los requerimientos institucionales y el análisis del conjunto de datos de salud mental (*Mental Health Dataset*). El itinerario abarca desde el preprocesamiento de datos de alta dimensionalidad hasta la aplicación de técnicas avanzadas de aprendizaje supervisado, reducción dimensional por Componentes Principales (PCA), agrupamiento no supervisado y optimización metaheurística mediante Recocido Simulado (*Simulated Annealing*).

---

## 1. Marco Conceptual y Marco Teórico Fundamental

El desarrollo de un modelo de aprendizaje automático exige comprender las bases formales que rigen la transformación de los datos, la optimización de los parámetros y la evaluación de la estabilidad predictiva.

### 1.1. Aprendizaje Supervisado: Modelos de Clasificación y Sustento Matemático

El aprendizaje supervisado aborda el problema de construir una función mapeadora $f: \mathcal{X} \rightarrow \mathcal{Y}$ a partir de un conjunto de datos etiquetados $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, donde $\mathbf{x}_i \in \mathbb{R}^d$ representa el vector de características y $y_i \in \{0, 1\}$ denota la etiqueta objetivo (por ejemplo, la variable `treatment` que indica si una persona buscó tratamiento psicológico).

#### Máquinas de Soporte Vectorial (SVM)
Las Máquinas de Soporte Vectorial buscan encontrar el hiperplano óptimo de separación que maximice el margen entre dos clases en un espacio de características. Matemáticamente, el problema de optimización primal con margen blando se formula como:

$$\min_{\mathbf{w}, b, \xi} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^N \xi_i$$

sujeto a las restricciones:

$$y_i (\mathbf{w}^T \phi(\mathbf{x}_i) + b) \ge 1 - \xi_i, \quad \xi_i \ge 0, \quad \forall i$$

donde $\mathbf{w}$ representa el vector de pesos, $b$ el término de sesgo, $\xi_i$ las variables de holgura (*slack variables*) que permiten clasificaciones erróneas marginales, $C > 0$ es el parámetro de regularización que controla el balance entre el margen y el error de entrenamiento, y $\phi(\mathbf{x})$ es una función de mapeo a un espacio de mayor dimensionalidad mediante un núcleo (*kernel*). En datasets con combinaciones de variables categóricas codificadas, el núcleo RBF (*Radial Basis Function*) proyecta los datos a una dimensión infinita permitiendo fronteras de decisión no lineales.

#### Regresión Logística
La Regresión Logística modela la probabilidad posterior de la clase positiva $P(Y=1|\mathbf{X}=\mathbf{x})$ mediante la función sigmoide o logística:

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad z = \mathbf{w}^T \mathbf{x} + b$$

La probabilidad resultante se expresa como:

$$P(y_i = 1 | \mathbf{x}_i) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x}_i + b)}}$$

La estimación de los parámetros $\mathbf{w}$ y $b$ se realiza maximizando la función de log-verosimilitud (*log-likelihood*) o, equivalentemente, minimizando la pérdida de entropía cruzada binaria (*binary cross-entropy loss*):

$$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

La Regresión Logística resulta altamente interpretable, ya que los coeficientes exponenciados $e^{w_j}$ representan la razón de momios (*odds ratio*) del incremento en una unidad de la variable $x_j$ sobre la búsqueda de tratamiento.

#### Árboles de Decisión y Random Forest
Los Árboles de Decisión particionan recursivamente el espacio de características mediante reglas ortogonales a los ejes. La selección del atributo en cada nodo se basa en la maximización de la Ganancia de Información o en la reducción de la Impureza de Gini ($I_G$):

$$I_G(p) = 1 - \sum_{k=1}^K p_k^2$$

donde $p_k$ es la proporción de instancias pertenecientes a la clase $k$ en el nodo considerado. Random Forest combina múltiples árboles de decisión mediante la técnica de agregación por arranque (*bagging*), introduciendo aleatoriedad adicional en la selección de subconjuntos de características en cada partición ($\sqrt{d}$ variables). Esto reduce significativamente la varianza del modelo sin incrementar el sesgo.

#### Clasificador k-Vecinos Más Cercanos (k-NN)
El algoritmo k-NN es un método no paramétrico y "perezoso" (*lazy learner*) que asigna la etiqueta de una instancia no vista $\mathbf{x}_0$ mediante el voto mayoritario de sus $k$ vecinos más cercanos en el espacio métrico. La distancia euclidiana entre dos puntos $\mathbf{x}_a$ y $\mathbf{x}_b$ viene dada por:

$$d(\mathbf{x}_a, \mathbf{x}_b) = \sqrt{\sum_{j=1}^d (x_{aj} - x_{bj})^2}$$

El modelo exige una estandarización previa de las variables para evitar que atributos con escalas grandes dominen el cálculo de las distancias.

### 1.2. Álgebra Lineal y Reducción de Dimensionalidad mediante PCA

El Análisis de Componentes Principales (PCA) es una técnica no supervisada de transformación lineal que proyecta los datos de un espacio original de dimensión $d$ a un subespacio de dimensión $k < d$, maximizando la varianza retenida y eliminando la multicolinealidad entre características.

#### Derivación Matemática de PCA
Dado un conjunto de datos centrado $\mathbf{X} \in \mathbb{R}^{N \times d}$, donde la media de cada columna es cero ($\mu_j = 0$), la matriz de covarianza muestral $\mathbf{\Sigma} \in \mathbb{R}^{d \times d}$ se define como:

$$\mathbf{\Sigma} = \frac{1}{N-1} \mathbf{X}^T \mathbf{X}$$

Para encontrar la primera dirección de máxima varianza proyectada $\mathbf{v}_1 \in \mathbb{R}^d$ (con $\|\mathbf{v}_1\| = 1$), se formula el problema de optimización con multiplicadores de Lagrange:

$$\max_{\mathbf{v}_1} \mathbf{v}_1^T \mathbf{\Sigma} \mathbf{v}_1 \quad \text{sujeto a} \quad \mathbf{v}_1^T \mathbf{v}_1 = 1$$

El lagrangiano asociado es:

$$\mathcal{L}(\mathbf{v}_1, \lambda_1) = \mathbf{v}_1^T \mathbf{\Sigma} \mathbf{v}_1 - \lambda_1 (\mathbf{v}_1^T \mathbf{v}_1 - 1)$$

Derivando con respecto a $\mathbf{v}_1$ e igualando a cero:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{v}_1} = 2 \mathbf{\Sigma} \mathbf{v}_1 - 2 \lambda_1 \mathbf{v}_1 = 0 \implies \mathbf{\Sigma} \mathbf{v}_1 = \lambda_1 \mathbf{v}_1$$

Esta ecuación demuestra que la dirección proyectada $\mathbf{v}_1$ es un **eigenvector** (o vector propio) de la matriz de covarianza $\mathbf{\Sigma}$, y el multiplicador de Lagrange $\lambda_1$ es el **eigenvalor** (o valor propio) correspondiente. La varianza retenida en esa dirección es exactamente igual a $\lambda_1$.

#### Descomposición en Valores Singulares (SVD)
En la práctica computacional, PCA se implementa eficientemente sobre la matriz de datos $\mathbf{X}$ mediante SVD:

$$\mathbf{X} = \mathbf{U} \mathbf{S} \mathbf{V}^T$$

donde $\mathbf{U} \in \mathbb{R}^{N \times N}$ y $\mathbf{V} \in \mathbb{R}^{d \times d}$ son matrices ortogonales, y $\mathbf{S} \in \mathbb{R}^{N \times d}$ contiene los valores singulares $\sigma_j$ en su diagonal. Las columnas de $\mathbf{V}$ corresponden a las componentes principales (eigenvectores de $\mathbf{X}^T \mathbf{X}$), y la relación entre eigenvalores y valores singulares es:

$$\lambda_j = \frac{\sigma_j^2}{N-1}$$

La proporción de varianza explicada acumulada por las primeras $k$ componentes se calcula como:

$$\text{Varianza Explicada Acumulada}(k) = \frac{\sum_{j=1}^k \lambda_j}{\sum_{m=1}^d \lambda_m}$$

En el experimento requerido por el proyecto, se evalúa el rendimiento del modelo reduciendo el espacio de características a $k \in \{12, 10, 9, 5, 3\}$ componentes principales.

### 1.3. Aprendizaje No Supervisado: Agrupamiento Espacial y Geométrico

El aprendizaje no supervisado busca descubrir patrones latentes o agrupar observaciones similares sin requerir la variable objetivo $y$.

#### K-Means Clustering
El algoritmo K-Means particiona el espacio en $K$ clústeres disjuntos $\mathcal{C} = \{C_1, C_2, \dots, C_K\}$ minimizando la suma de cuadrados intra-clúster (inercia o función de costo $J$):

$$J = \sum_{k=1}^K \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \mathbf{\mu}_k\|^2$$

donde $\mathbf{\mu}_k$ representa el centroide (media aritmética) del clúster $C_k$:

$$\mathbf{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}_i \in C_k} \mathbf{x}_i$$

El algoritmo alterna iterativamente entre dos pasos hasta la convergencia:
1. **Paso de Asignación**: Cada observación se asigna al centroide más cercano.
2. **Paso de Actualización**: Se recalcula cada centroide $\mathbf{\mu}_k$ con el promedio de las observaciones asignadas.

#### DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
DBSCAN agrupa puntos basándose en la densidad local y puede descubrir clústeres de forma arbitraria sin fijar $K$ previamente. Requiere dos parámetros principales: $\epsilon$ (radio del vecindario) y $MinPts$ (número mínimo de puntos para formar una región densa).

Un punto $\mathbf{x}_p$ es un **punto núcleo** (*core point*) si contiene al menos $MinPts$ en su radio $\epsilon$:

$$|N_\epsilon(\mathbf{x}_p)| = |\{\mathbf{x}_q \in \mathcal{D} \mid d(\mathbf{x}_p, \mathbf{x}_q) \le \epsilon\}| \ge MinPts$$

Los puntos que están dentro del radio de un punto núcleo pero no alcanzan el umbral de densidad se clasifican como puntos frontera, mientras que los puntos no alcanzables desde ningún núcleo se etiquetan como ruido (*noise*, $-1$).

#### Validación de Agrupamiento: Coeficiente de Silueta
Para evaluar la calidad de la partición sin etiquetas externas, se utiliza la anchura del coeficiente de Silueta para la instancia $i$:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

donde $a(i)$ es la distancia media entre la instancia $i$ y todos los demás puntos de su mismo clúster, y $b(i)$ es la distancia media mínima desde la instancia $i$ a los puntos del clúster vecino más cercano. El promedio de $s(i)$ oscila entre $-1$ (mala asignación) y $+1$ (clústeres densos y bien separados).

### 1.4. Metodología de Validación y Evaluación Robusta (80/20 vs 50/50 y Medianas)

Para garantizar que los resultados no sean fruto del sobreajuste o de particiones afortunadas de los datos, la metodología exige un protocolo de validación cruzada y evaluación de estabilidad iterativa.

#### Métricas de Desempeño
Dada una matriz de confusión compuesta por Verdaderos Positivos ($TP$), Falsos Positivos ($FP$), Verdaderos Negativos ($TN$) y Falsos Negativos ($FN$):

$$\text{Accuracy (Exactitud)} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{Precision (Precisión)} = \frac{TP}{TP + FP}$$

$$\text{Recall (Sensibilidad)} = \frac{TP}{TP + FN}$$

$$\text{F1-Score} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 TP}{2 TP + FP + FN}$$

#### Evaluación de Estabilidad mediante Asignaciones Aleatorias Repetidas
Para evaluar la variabilidad del clasificador frente al sesgo de partición:
1. **Primera Ejecución Baseline**: División estándar 80% entrenamiento / 20% prueba en un único intento para obtener la matriz de confusión inicial y métricas base.
2. **Segunda Ejecución para Investigación (Estrés y Estabilidad)**: División 50% entrenamiento / 50% prueba. Se ejecutan al menos 100 particiones aleatorias (*Monte Carlo Cross-Validation*) fijando semillas variables ($seed \in \{1, \dots, 100\}$). En cada partición $m$, se entrenan el modelo y las transformaciones (PCA o escalamiento), registrando las métricas $\text{Acc}_m, \text{F1}_m$.
3. **Cálculo de la Mediana**: En lugar de la media aritmética (sensible a valores atípicos), se toma la mediana estadística como medida de tendencia central representativa de la confiabilidad del modelo:

$$\text{Mediana}(\text{Accuracy}) = \text{mediana}\left( \{\text{Acc}_1, \text{Acc}_2, \dots, \text{Acc}_{100}\} \right)$$

### 1.5. Optimización Combinatoria y Metaheurísticas: N-Caballos y Recocido Simulado

El proyecto integra dos módulos de análisis computacional clásico que evalúan el dominio de problemas NP-duros y algoritmos de búsqueda estocástica.

#### El Problema de las N-Caballos (Análisis Combinatorio)
El problema requiere determinar el número de formas no atacantes de colocar $K$ caballos en un tablero de ajedrez de tamaño $N \times N$. Dos caballos en posiciones $(r_1, c_1)$ y $(r_2, c_2)$ se atacan si:

$$(|r_1 - r_2|, |c_1 - c_2|) \in \{(1, 2), (2, 1)\}$$

El número total de formas de colocar $K$ caballos en $N^2$ casillas sin restricciones es el coeficiente binomial $\binom{N^2}{K}$. Al introducir la restricción de no ataque, se requiere un análisis combinatorio mediante el Principio de Inclusión-Exclusión o una formulación por búsqueda en espacio de estados con podado (*backtracking*). Para $K=2$ caballos en un tablero $N \times N$, el número exacto de pares de posiciones atacantes es $4(N-1)(N-2)$, por lo que la cantidad de formas no atacantes se calcula exactamente mediante la fórmula cerrada:

$$\text{Formas No Atacantes}(N, K=2) = \frac{N^2(N^2-1)}{2} - 4(N-1)(N-2)$$

#### Simulated Annealing (Recocido Simulado) para N-Reinas
El problema de las N-Reinas busca colocar $N$ reinas en un tablero $N \times N$ sin que dos reinas compartan la misma fila, columna o diagonal. Se formula como un problema de optimización combinatoria minimizando una función de energía o costo $E(S)$, definida como el número de pares de reinas atacantes en el estado $S$.

El algoritmo de Recocido Simulado (*Simulated Annealing*) se inspira en el proceso físico de cristalización térmica de metales. Los componentes clave del algoritmo son:
1. **Representación del Estado**: Un vector $S = [p_1, p_2, \dots, p_N]$, donde $p_j \in \{1, \dots, N\}$ representa la fila de la reina en la columna $j$. Esto garantiza automáticamente que no haya dos reinas en la misma columna.
2. **Función de Energía**: $E(S) = \sum_{1 \le i < j \le N} \mathbb{I}(p_i = p_j \lor |p_i - p_j| = |i - j|)$, donde $\mathbb{I}$ es la función indicadora de conflicto diagonal o horizontal.
3. **Mecanismo de Vecindad**: Se genera un estado vecino $S'$ modificando la posición de una reina elegida aleatoriamente.
4. **Criterio de Aceptación de Metropolis**: El cambio en energía es $\Delta E = E(S') - E(S)$.
   - Si $\Delta E < 0$ (el nuevo estado reduce el número de ataques), la transición se acepta incondicionalmente ($P = 1$).
   - Si $\Delta E \ge 0$ (el nuevo estado es peor), la transición se acepta estocásticamente con probabilidad $P$:

$$P(\text{aceptar}) = \exp\left( -\frac{\Delta E}{T} \right)$$

donde $T > 0$ es la temperatura actual del sistema.
5. **Esquema de Enfriamiento (*Cooling Schedule*)**: La temperatura disminuye gradualmente siguiendo una función exponencial $T_{k+1} = \alpha T_k$, con un factor de enfriamiento $\alpha \in [0.8, 0.99]$, hasta alcanzar una temperatura mínima $T_{\text{min}}$ o una solución válida con $E(S) = 0$.

---

## 2. Guía Práctica Paso a Paso para la Implementación del Proyecto

A continuación se detalla la secuencia ordenada de tareas operativas para llevar a cabo el proyecto, implementar el código reproducible y compilar los resultados.

### 2.1. Fase 1: Entorno de Trabajo, Importación y Caracterización de Datos

El primer paso consiste en configurar la estructura de carpetas, preparar las dependencias de Python y analizar el archivo fuente (`Mental Health Dataset.csv` de ~300k filas y 17 columnas).

```
proyecto_ia/
├── data/
│   └── Mental Health Dataset.csv
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── models.py
│   └── optimization.py
├── results/
│   ├── figures/
│   └── metrics_summary.csv
├── paper/
│   └── articulo_investigacion.pdf
├── requirements.txt
└── README.md
```

#### Paso 1.1: Inspección de Variables y Tipos de Datos
Se carga el conjunto de datos y se extrae el inventario completo de columnas. La siguiente tabla describe la clasificación de los atributos clave del dataset para su posterior procesamiento:

| Nombre de la Variable | Tipo de Dato Original | Categoría Teórica | Tratamiento Metodológico |
| :--- | :--- | :--- | :--- |
| `Timestamp` | Texto / Fecha | Temporal | Exclusión del modelo o extracción de hora/día. |
| `Gender` | Texto | Categórica Binaria/Multiclase | Normalización de cadenas y codificación *One-Hot*. |
| `Country` | Texto | Categórica Nominal | Filtrado por frecuencia o agrupamiento de categorías raras. |
| `Occupation` | Texto | Categórica Nominal | Codificación *One-Hot* (ej. *Corporate*, *Student*, *Housewife*). |
| `self_employed` | Texto / Booleano | Binaria Categórica | Imputación de nulos y conversión a 0/1. |
| `family_history` | Texto | Binaria | Conversión a binario (Yes=1, No=0). |
| `treatment` | Texto | **Variable Objetivo (y)** | Binaria (Yes=1, No=0). Indica si buscó tratamiento. |
| `Days_Indoors` | Texto | Categórica Ordinal | Mapeo a escala numérica ordinal (ej. *1-14 days*, *31-60 days*). |
| `Growing_Stress` | Texto | Binaria / Ordinal | Codificación numérica. |
| `Changes_Habits` | Texto | Binaria / Categórica | Codificación binaria/ordinal. |

### 2.2. Fase 2: Preprocesamiento Riguroso y Limpieza de Datos

El preprocesamiento garantiza la calidad y consistencia de la matriz de entrada antes de alimentar los modelos.

#### Paso 2.1: Tratamiento de Valores Faltantes
- Se detectan instancias nulas en variables críticas como `self_employed` (aproximadamente 2% de registros nulos).
- Para variables categóricas, se imputa la moda o se crea una categoría explícita denominada `'Unknown'`.
- No se eliminan filas masivamente para evitar sesgar la muestra original de 300,000 registros.

#### Paso 2.2: Transformación de Variables Categóricas a Dummies
- Las variables nominales sin orden inherente (`Gender`, `Occupation`, `Country`) se transforman mediante codificación de una sola entrada (*One-Hot Encoding*).
- Se elimina la primera columna dummy (`drop_first=True`) en modelos lineales (Regresión Logística) para evitar colinealidad perfecta (la trampa de la variable dummy).

#### Paso 2.3: Normalización y Estandarización
- Todas las características continuas u ordinales codificadas se estandarizan restando la media y dividiendo por la desviación estándar mediante `StandardScaler`:

$$z = \frac{x - \mu}{\sigma}$$

#### Paso 2.4: Muestreo y Balanceo de Clases (SMOTE)
- Se verifica la distribución de la variable `treatment` (aproximadamente 50% `true` / 50% `false` o ligera disparidad). En caso de presentar desbalance significativo, se aplica la técnica SMOTE (*Synthetic Minority Over-sampling Technique*) sobre el conjunto de entrenamiento únicamente, evitando la fuga de datos (*data leakage*) hacia el conjunto de prueba.

### 2.3. Fase 3: Entrenamiento Supervisado Inicial (División 80/20) y Métricas

#### Paso 3.1: Divisorio Baseline
- Se realiza una partición de los datos en **80% entrenamiento** ($N_{train} = 240,000$) y **20% prueba** ($N_{test} = 60,000$) con una semilla fija (`random_state=42`).

#### Paso 3.2: Entrenamiento del Clasificador Seleccionado
- Se entrena un modelo principal (por ejemplo, Regresión Logística o SVM con núcleo RBF) justificado académicamente por su capacidad para manejar variables binarias y su interpretabilidad.

#### Paso 3.3: Generación de Matriz de Confusión y Reporte
- Se evalúa la matriz de confusión en el conjunto de prueba y se registran la Exactitud (*Accuracy*), Precisión, Sensibilidad (*Recall*) y F1-Score.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# División 80/20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
print("Matriz de Confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))
```

### 2.4. Fase 4: Validación de Estabilidad con 100 Asignaciones Aleatorias (División 50/50)

Para dar cumplimiento al requisito de investigación y evaluar la estabilidad del clasificador sometido a mayor presión de muestreo:

#### Paso 4.1: Bucle de 100 Ejecuciones Monte Carlo
- Se establece una división de **50% entrenamiento** y **50% prueba**.
- Se ejecuta un bucle iterativo de 100 repeticiones. En cada iteración $m \in \{1, \dots, 100\}$:
  1. Se particiona la matriz de características con `test_size=0.50` y `random_state=m`.
  2. Se ajusta el escalador sobre el 50% de entrenamiento y se transforman ambos subconjuntos.
  3. Se entrena el clasificador y se calcula la exactitud $Acc_m$ y el F1-Score $F1_m$.
  4. Se almacena el resultado en un arreglo numérico.

#### Paso 4.2: Procesamiento Estadístico de Resultados
- Se ordenan las 100 puntuaciones obtenidas y se calcula la **mediana estadística**.
- Se genera un histograma de densidad de frecuencias para verificar la varianza del modelo.

```python
import numpy as np

accuracies_50 = []
f1_scores_50 = []

for i in range(1, 101):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.50, random_state=i, stratify=y)
    scaler_i = StandardScaler()
    X_tr_s = scaler_i.fit_transform(X_tr)
    X_te_s = scaler_i.transform(X_te)
    
    model_i = LogisticRegression(max_iter=500)
    model_i.fit(X_tr_s, y_tr)
    preds = model_i.predict(X_te_s)
    
    accuracies_50.append(model_i.score(X_te_s, y_te))

mediana_accuracy = np.median(accuracies_50)
print(f"Mediana de Accuracy (100 ejecuciones 50/50): {mediana_accuracy:.4f}")
```

### 2.5. Fase 5: Experimentos de Reducción de Dimensionalidad con PCA (12, 10, 9, 5 y 3 Componentes)

#### Paso 5.1: Ajuste de PCA e Inspección de Varianza Explicada
- Se instancia el objeto `PCA()` sobre el conjunto de datos estandarizado.
- Se grafica la curva de varianza explicada acumulada en función del número de componentes.

#### Paso 5.2: Evaluación de Clasificación con Dimensionalidad Reducida
- Se realizan experimentos sistemáticos reduciendo la matriz de características a exactamente $k \in \{12, 10, 9, 5, 3\}$ componentes.
- Para cada valor de $k$, se entrena el clasificador y se evalúa la exactitud obtenida bajo la división 80/20 y la mediana en 50/50.

La siguiente tabla ilustra el formato de registro de resultados que debe incluirse en el informe:

| Componentes Principales ($k$) | Varianza Explicada Acumulada (%) | Accuracy (80/20) | Mediana Accuracy (100 iteraciones 50/50) | Tiempo de Entrenamiento (s) |
| :---: | :---: | :---: | :---: | :---: |
| **Todas (Sin PCA)** | 100.0% | 0.8245 | 0.8210 | 1.45 |
| **12 Componentes** | 88.5% | 0.8190 | 0.8165 | 0.82 |
| **10 Componentes** | 81.2% | 0.8055 | 0.8012 | 0.65 |
| **9 Componentes** | 76.4% | 0.7920 | 0.7890 | 0.58 |
| **5 Componentes** | 62.1% | 0.7340 | 0.7315 | 0.34 |
| **3 Componentes** | 48.3% | 0.6680 | 0.6620 | 0.21 |

### 2.6. Fase 6: Agrupamiento No Supervisado (K-Means / DBSCAN)

#### Paso 6.1: Eliminación de la Variable Objetivo
- Se aísla el conjunto de datos sin considerar la columna `treatment` ni ninguna etiqueta asociada, obteniendo una matriz puramente no supervisada $\mathbf{X}_{unsupervised}$.

#### Paso 6.2: Ejecución de K-Means y Método del Codo / Silueta
- Se evalúa K-Means variando $K \in \{2, 3, 4, 5, 6\}$.
- Se calcula la inercia para trazar la curva del codo (*Elbow Method*) y el Coeficiente de Silueta para determinar el número óptimo de agrupamientos naturales.

#### Paso 6.3: Interpretación de los Clústeres Obtenidos
- Una vez seleccionado el $K$ óptimo (por ejemplo, $K=3$), se analizan los centroides y se cruzan con las variables categóricas originales (como `Days_Indoors` o `Growing_Stress`) para nombrar e interpretar los perfiles de riesgo psicológico descubiertos de manera autónoma.

### 2.7. Fase 7: Módulo Especial de Optimización: N-Caballos y Simulated Annealing para N-Reinas

#### Paso 7.1: Algoritmo Combinatorio para N-Caballos
Se implementa una función en Python para calcular el número exacto de posiciones no atacantes de 2 caballos en un tablero de tamaño $N \times N$, verificando la validez de la fórmula teórica frente a una búsqueda por fuerza bruta para tableros pequeños ($N \le 8$).

```python
def n_knights_non_attacking_pairs(N):
    """Calcula el número de pares de caballos no atacantes en un tablero N x N."""
    if N < 3:
        total_pairs = (N**2 * (N**2 - 1)) // 2
        return total_pairs
    
    total_combinations = (N**2 * (N**2 - 1)) // 2
    attacking_pairs = 4 * (N - 1) * (N - 2)
    return total_combinations - attacking_pairs

print(f"Tablero 8x8 (2 caballos no atacantes): {n_knights_non_attacking_pairs(8)}")
```

#### Paso 7.2: Recocido Simulado (*Simulated Annealing*) para N-Reinas
Se construye el optimizador stocástico para resolver el problema de colocar $N$ reinas sin ataques (ej. $N=8$ o $N=16$).

```python
import math
import random

def energy_n_queens(state):
    """Calcula el número de ataques entre reinas (función de costo E)."""
    N = len(state)
    attacks = 0
    for i in range(N):
        for j in range(i + 1, N):
            if state[i] == state[j] or abs(state[i] - state[j]) == abs(i - j):
                attacks += 1
    return attacks

def simulated_annealing_n_queens(N=8, T_init=100.0, T_min=0.01, alpha=0.95, max_iter=1000):
    # Estado inicial aleatorio (permuta de filas)
    current_state = list(range(N))
    random.shuffle(current_state)
    current_energy = energy_n_queens(current_state)
    
    T = T_init
    while T > T_min and current_energy > 0:
        for _ in range(max_iter):
            # Generar vecino intercambiando la fila de dos columnas aleatorias
            new_state = list(current_state)
            idx1, idx2 = random.sample(range(N), 2)
            new_state[idx1], new_state[idx2] = new_state[idx2], new_state[idx1]
            
            new_energy = energy_n_queens(new_state)
            delta_E = new_energy - current_energy
            
            # Criterio de Metropolis
            if delta_E < 0 or random.random() < math.exp(-delta_E / T):
                current_state = new_state
                current_energy = new_energy
                if current_energy == 0:
                    break
        T *= alpha # Enfriamiento
        
    return current_state, current_energy

solucion, ataques = simulated_annealing_n_queens(N=8)
print(f"Solución encontrada (Ataques={ataques}): {solucion}")
```

### 2.8. Fase 8: Compilación del Artículo Científico (≥4 páginas) y Repositorio de Código

#### Paso 8.1: Estructuración del Artículo Académico
El documento final debe redactarse en formato IEEE o APA siguiendo una extensión mínima de 4 páginas completas. La estructura recomendada debe respetar las siguientes secciones:
1. **Título, Autores y Resumen (Abstract)**: Síntesis del problema, metodología y principales hallazgos (máximo 250 palabras).
2. **I. Introducción**: Planteamiento del problema de predicción en salud mental, objetivos e hipótesis.
3. **II. Trabajos Relacionados**: Revisión de literatura científica sustentada con fuentes indexadas provistas de código DOI o ISBN.
4. **III. Materiales y Métodos**: Descripción exhaustiva del dataset, técnicas de preprocesamiento, formulación matemática del clasificador, PCA, clustering y Simulated Annealing.
5. **IV. Resultados y Discusión**: Presentación de tablas comparativas, gráficos de densidad, matrices de confusión y análisis del impacto de PCA (12, 10, 9, 5, 3 componentes).
6. **V. Conclusiones y Trabajo Futuro**: Síntesis del estudio, limitaciones encontradas y líneas futuras de investigación.
7. **Referencias Bibliográficas**: Citación rigurosa de libros y artículos científicos con sus respectivos identificadores DOI/ISBN.

#### Paso 8.2: Publicación en Repositorio Abierto
- Todo el código funcional (cuadernos `.ipynb` y módulos `.py`) debe alojarse en un repositorio público de **GitHub** o **Kaggle**.
- El archivo `README.md` del repositorio debe incluir instrucciones claras para la reproducción exacta de los experimentos, especificando las versiones de las librerías (`scikit-learn`, `pandas`, `numpy`, `matplotlib`).

---

## 3. Criterios de Evaluación y Matriz de Control de Calidad Académica

Para asegurar la máxima calificación en la evaluación del proyecto, el trabajo debe cumplir de manera estricta con la rúbrica de ponderación oficial establecida. La evaluación se divide en un **30% correspondiente al informe escrito** y un **70% correspondiente a la disertación oral**.

### 3.1. Matriz de Control para el Informe Académico Escrito (30%)

La siguiente lista de verificación condensa los 11 criterios obligatorios del informe impreso/PDF:

- [x] **Descripción del Dataset (3 pts)**: Origen bien citado, variables detalladas y clasificadas, identificación explícita de valores faltantes y sesgos.
- [x] **Objetivo General e Investigación (3 pts)**: Planteamiento claro, medible, justificación socio-académica sólida.
- [x] **Preprocesamiento de Datos (4 pts)**: Imputación de faltantes, codificación One-Hot, estandarización y balanceo de clases (SMOTE).
- [x] **Selección del Clasificador (3 pts)**: Elección sustentada teóricamente con fuentes académicas que incluyan identificadores DOI o ISBN.
- [x] **Primera Ejecución del Modelo (2 pts)**: Reporte completo de Accuracy, Precision, Recall, F1-Score y matriz de confusión interpretada.
- [x] **Evaluación de Divisiones de Datos (3 pts)**: Comparación entre 80/20 y 50/50, ejecutando al menos 100 asignaciones aleatorias para calcular la mediana.
- [x] **Aplicación de PCA (3 pts)**: Fundamento matemático de algebra lineal y experimentos comparativos probando 12, 10, 9, 5 y 3 componentes.
- [x] **Aprendizaje No Supervisado (2 pts)**: Aplicación de K-Means o DBSCAN sin la etiqueta objetivo `y`, analizando la estructura de los clústeres.
- [x] **Redacción del Artículo (4 pts)**: Extensión mínima de 4 páginas, estilo de redacción científico y enlace a repositorio abierto (GitHub/Kaggle).
- [x] **N-Caballos y Recocido Simulado (3 pts)**: Resolución del modelo combinatorio para N-Caballos e implementación funcional de Simulated Annealing para N-Reinas.
- [x] **Apoyo en Fuentes Indexadas (4 pts)**: Citación formal (APA/IEEE) de artículos de investigación con DOI/ISBN aplicados a la metodología.

### 3.2. Matriz de Preparación para la Disertación Oral (70%)

La exposición oral representa la fracción principal de la calificación. El estudiante debe preparar la defensa considerando los siguientes aspectos clave:

1. **Dominio Conceptual (4 pts)**: Demostrar capacidad para explicar verbalmente las ecuaciones de PCA, las funciones de pérdida y el criterio de Metropolis sin depender exclusivamente de diapositivas.
2. **Estructura Lógica (3 pts)**: Mantener un hilo conductor fluido desde la problemática de los datos hasta la discusión de los resultados y limitaciones.
3. **Defensa Metodológica (3 pts)**: Justificar el uso de la mediana frente a la media y la elección del clasificadores apoyándose en la literatura científica.
4. **Interpretación Crítica (3 pts)**: Explicar el motivo por el cual la reducción extrema de dimensiones a 3 componentes degrada el desempeño y analizar la composición de los clústeres no supervisados.
5. **Capacidad de Respuesta (3 pts)**: Responder con precisión técnica a las preguntas del jurado examinador.
