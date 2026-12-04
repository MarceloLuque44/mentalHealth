# Análisis de salud mental

El proyecto estudia la asociación entre respuestas de una encuesta y la variable binaria `treatment`. Incluye regresión logística, 100 divisiones por grupos, PCA, K-means, conteo de caballos y recocido simulado para reinas. El informe académico está en `metadata/informe.tex`; la ejecución está en `analisis.ipynb`. Es un ejercicio académico, no una herramienta de diagnóstico.

## Preparación y ejecución

Se comprobó con Python 3.14 y las versiones siguientes: pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2, nbformat 5.11.1, nbclient 0.11.0 e ipykernel 7.4.0. En PowerShell, desde la raíz:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas==3.1.2 numpy==2.5.5 scikit-learn==1.9.1 matplotlib==3.11.2 nbformat==5.11.1 nbclient==0.11.0 ipykernel==7.4.0 jupyterlab
.\.venv\Scripts\python.exe -m jupyter lab
```

Abra `analisis.ipynb`, seleccione el kernel del entorno y ejecute todas las celdas en orden desde la raíz del proyecto. El archivo `Mental Health Dataset.csv` debe estar junto al cuaderno. La ejecución crea `resultados/estabilidad.csv`, `resultados/pca.csv`, `resultados/clusters.csv` y `resultados/resumen.json`; los sobrescribe en cada ejecución. El cuaderno contiene las salidas textuales de una ejecución; los gráficos se muestran al ejecutarlo en Jupyter.

Para compilar el informe, instale una distribución LaTeX con soporte de español y ejecute desde `metadata`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error informe.tex
pdflatex -interaction=nonstopmode -halt-on-error informe.tex
```

## Decisiones técnicas

- Se parte del CSV individual de 292.364 filas; los siete CSV adicionales son indicadores agregados independientes y no se fusionan sin una clave válida.
- Se elimina `Timestamp`, se deduplican combinaciones de predictores y etiqueta y se muestrean 5.000 con semilla 42. La unidad de análisis es una combinación de respuestas, no necesariamente una persona. Para ampliar el análisis, cambie el tamaño de muestra en la celda de preparación y vuelva a generar todas las métricas y el informe.
- `GroupShuffleSplit` agrupa combinaciones idénticas de predictores, aun cuando tienen etiquetas contradictorias. Las fracciones de filas son aproximadas y las clases no se estratifican. No se conocen identificadores personales; la división no garantiza independencia de participantes ni evita perfiles similares.
- Los faltantes se codifican como categoría y `OneHotEncoder(handle_unknown='ignore')` se ajusta en cada entrenamiento, seguido de `StandardScaler` y regresión logística. No se aplica SMOTE. Un grupo de dummies desconocido se transforma en ceros; las variables temporales y el orden natural de algunas categorías no se modelan.
- Las 100 divisiones 50/50 evalúan el modelo sin PCA; las cinco variantes PCA se comparan en la misma división 80/20. Elegir un modelo a partir de esa prueba requeriría una evaluación final independiente. Los valores de las particiones no son mediciones independientes.
- K-means usa todos los predictores de la muestra y ninguna etiqueta. La silueta se calcula sobre hasta 2.000 observaciones fijas. Las dummies estandarizadas y las categorías raras influyen en la distancia; no debe interpretarse un clúster como diagnóstico.
- `caballos(n, k)` enumera exactamente combinaciones y su costo aumenta exponencialmente; utilícela en tableros pequeños. El recocido de reinas tiene semilla y reinicios fijos; devuelve el mejor estado aunque no alcance energía cero.

Las fuentes del conjunto aparecen en `metadata/enlaces.md` y la guía de partida en `metadata/informe-base-teorica-practica-ia.md`. Las cifras de ejemplo de esa guía no son resultados experimentales. No se ha publicado el código en un repositorio abierto; ese paso requiere disponer de un destino.


## Flujo del proyecto

```mermaid
flowchart TD
    A["Mental Health Dataset.csv"] --> B["Explorar dimensiones, clases, faltantes y duplicados"]
    B --> C["Eliminar Timestamp y duplicados; filtrar etiquetas y tomar hasta 5.000 filas"]
    C --> D["Separar predictores y etiqueta; agrupar perfiles id?nticos"]
    D --> E["Divisi?n por grupos: aproximadamente 80/20"]
    E --> F["One-hot + escalado + regresi?n log?stica"]
    F --> G["M?tricas y matriz de confusi?n"]
    D --> H["100 divisiones por grupos: aproximadamente 50/50"]
    H --> I["Entrenar y evaluar el modelo en cada divisi?n"]
    I --> J["estabilidad.csv y histograma"]
    E --> K["Comparar PCA con 12, 10, 9, 5 y 3 componentes"]
    K --> L["pca.csv"]
    D --> M["One-hot + escalado sobre toda la muestra, sin etiquetas"]
    M --> N["K-means para K de 2 a 6; seleccionar por silueta"]
    N --> O["clusters.csv y descripci?n de grupos"]
    P["Problemas combinatorios independientes"] --> Q["Conteo de caballos y verificaci?n de f?rmula"]
    P --> R["Recocido simulado para ocho reinas"]
    G --> S["resumen.json"]
    J --> S
    L --> S
    O --> S
    Q --> S
    R --> S
    S --> T["Resultados utilizados en el informe acad?mico"]
```

Los siete CSV adicionales son fuentes agregadas independientes: no intervienen en la ejecuci?n del cuaderno. Los ejercicios de caballos y reinas son independientes del an?lisis de la encuesta.

## Gu?a del c?digo Python

Todo el c?digo ejecutable descrito a continuaci?n est? en `analisis.ipynb`. Las celdas se ejecutan en orden y comparten variables. Los fragmentos son extractos; ejecute el cuaderno completo para disponer de sus importaciones y datos.

### 1. Carga y exploraci?n

```python
SEED = 42
OUT = Path('resultados')
OUT.mkdir(exist_ok=True)
df = pd.read_csv('Mental Health Dataset.csv')
print(df.shape, df['treatment'].value_counts(dropna=False))
print(df.isna().sum(), df.duplicated().sum())
```

`Path` representa la carpeta de salida y `mkdir(exist_ok=True)` la crea si no existe. `pd.read_csv` carga el archivo como un DataFrame. `shape` muestra filas y columnas; `value_counts(dropna=False)` cuenta etiquetas e incluye valores faltantes. `isna` y `sum` cuentan faltantes; `duplicated` identifica filas repetidas. Tambi?n se usa `drop` para revisar duplicados sin la fecha, `nunique` para contar categor?as y `to_string` para mostrar tablas completas.

### 2. Preparaci?n y separaci?n por grupos

```python
data = df.drop(columns='Timestamp').drop_duplicates().copy()
data = data[data.treatment.isin(['Yes', 'No'])].sample(
    n=min(5000, len(data)), random_state=SEED
).copy()
X = data.drop(columns='treatment').fillna('__MISSING__').astype(str)
y = data.treatment.eq('Yes').astype(int).to_numpy()
groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]
```

`drop` elimina columnas y `drop_duplicates` conserva una fila por combinaci?n de predictores y etiqueta. `isin` filtra las etiquetas v?lidas; `sample` selecciona como m?ximo 5.000 filas de forma reproducible, y `copy` crea una copia. `fillna` representa cada faltante con una categor?a expl?cita y `astype(str)` convierte los predictores a texto. `eq` compara la etiqueta con `Yes`, `astype(int)` la convierte en 1 o 0 y `to_numpy` obtiene un arreglo. `MultiIndex.from_frame` representa los perfiles de predictores y `factorize` asigna el mismo grupo a perfiles id?nticos. `len`, `min` y `np.unique` sirven para contar y limitar el tama?o; `del` y `gc.collect` liberan referencias y solicitan recolecci?n de memoria.

```python
def split(test_size, seed):
    tr, te = next(GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    ).split(X, y, groups))
    assert not set(groups[tr]) & set(groups[te])
    return tr, te
```

`split(test_size, seed)` devuelve ?ndices de entrenamiento y prueba. `GroupShuffleSplit.split` mantiene juntos los perfiles id?nticos; `next` toma la ?nica partici?n generada. `set` y `assert` comprueban que ning?n grupo aparezca en ambos conjuntos. El cuaderno tambi?n usa `groupby`, `nunique`, `gt` y `sum` para contar grupos con etiquetas contradictorias, y `value_counts`, `sort_index` y `to_dict` para resumir las clases.

### 3. Modelo y m?tricas

```python
def model(k=None):
    steps = [('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
             ('scale', StandardScaler())]
    if k is not None:
        steps.append(('pca', PCA(n_components=k, svd_solver='full')))
    steps.append(('clf', LogisticRegression(max_iter=1000, random_state=SEED)))
    return Pipeline(steps)
```

`model(k=None)` construye un flujo de clasificaci?n. `OneHotEncoder` convierte categor?as en columnas binarias y permite categor?as desconocidas en prueba; `StandardScaler` estandariza las columnas. Si se especifica `k`, `PCA` reduce la dimensi?n antes de `LogisticRegression`, que ajusta el clasificador. `Pipeline` asegura que las transformaciones se ajusten junto con el modelo usando los datos de entrenamiento. `append` a?ade pasos a la lista. En el cuaderno, `fit` entrena, `predict` predice e `iloc` selecciona filas por posici?n.

```python
def metrics(ytrue, pred):
    return {'accuracy': accuracy_score(ytrue, pred),
            'precision': precision_score(ytrue, pred, zero_division=0),
            'recall': recall_score(ytrue, pred, zero_division=0),
            'f1': f1_score(ytrue, pred, zero_division=0)}
```

`metrics(ytrue, pred)` devuelve exactitud, precisi?n, sensibilidad y F1 mediante las funciones correspondientes de scikit-learn. `zero_division=0` establece cero cuando una raz?n no est? definida. `confusion_matrix` calcula los verdaderos negativos, falsos positivos, falsos negativos y verdaderos positivos, en ese orden de filas y columnas. El primer ensayo usa una divisi?n por grupos aproximadamente 80/20.

### 4. Estabilidad y reducci?n dimensional

```python
for seed in range(1, 101):
    a, b = split(.5, seed)
    m = model().fit(X.iloc[a], y[a])
    runs.append({'seed': seed, 'test_fraction': len(b)/len(y),
                 **metrics(y[b], m.predict(X.iloc[b]))})
runs = pd.DataFrame(runs)
runs.to_csv(OUT/'estabilidad.csv', index=False)
```

`range` genera las 100 semillas; en cada repetici?n se construye y entrena un modelo nuevo. `pd.DataFrame` re?ne los resultados y `to_csv` los guarda sin ?ndice. `agg`, `median`, `min`, `max` y `round` resumen las m?tricas; `time.time` mide el tiempo transcurrido. `hist` construye el histograma, `ax.set` a?ade etiquetas y t?tulo, y `plt.show` lo muestra.

Para PCA, el cuaderno llama a `model(k)` con 12, 10, 9, 5 y 3 componentes sobre la misma divisi?n 80/20. `named_steps` permite acceder al paso PCA y `explained_variance_ratio_.sum()` suma la proporci?n de varianza explicada. La tabla se guarda en `resultados/pca.csv`.

### 5. Agrupamiento K-means

```python
Z = transform.fit_transform(X)
rng = np.random.default_rng(SEED)
sample_idx = rng.choice(len(X), size=min(2000, len(X)), replace=False)
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(Z)
    score = silhouette_score(Z[sample_idx], km.labels_[sample_idx])
```

`fit_transform` ajusta la codificaci?n y el escalado sobre todos los predictores y devuelve sus valores transformados, sin usar `treatment`. `np.random.default_rng` crea un generador reproducible y `choice` selecciona hasta 2.000 filas sin reemplazo para la silueta. `KMeans.fit` ajusta cada agrupamiento; `labels_` contiene sus etiquetas e `inertia_` la suma de distancias cuadr?ticas a los centroides. `silhouette_score` mide la separaci?n en la muestra fija. `idxmax` y `loc` permiten elegir el K con mayor silueta; `pd.crosstab(..., normalize='index')` describe la distribuci?n de categor?as dentro de cada grupo. Los resultados se guardan en `resultados/clusters.csv`.

### 6. Caballos y reinas

```python
def caballos(n, k):
    # Comprueba argumentos y recorre las casillas sin repetir combinaciones.
    # search(start, chosen) agrega casillas compatibles de manera recursiva.
    ...

def dos_caballos(n):
    return math.comb(n*n, 2) - 4*max(n-1, 0)*max(n-2, 0)
```

`caballos(n, k)` cuenta exactamente las formas de colocar `k` caballos en un tablero de `n ? n` sin que se ataquen. Su funci?n interna `search(start, chosen)` explora combinaciones, comprueba movimientos con `all` y `abs`, y poda ramas sin suficientes casillas. Lanza `ValueError` para dimensiones inv?lidas. `dos_caballos(n)` calcula el caso de dos caballos mediante `math.comb` y resta las parejas atacantes; `max` maneja tableros peque?os. Un `assert` contrasta ambas formas de c?lculo para los tama?os utilizados. Los puntos suspensivos del extracto representan c?digo omitido; la implementaci?n completa est? en el cuaderno.

```python
def energia(s):
    return sum(abs(s[i]-s[j]) == j-i
               for i, j in combinations(range(len(s)), 2))

solution, energy = recocido(n=8, seed=42, reinicios=20)
```

`energia(s)` cuenta ataques diagonales entre reinas: `combinations` genera pares de columnas y `sum` cuenta las comparaciones verdaderas. Cada estado es una permutaci?n que coloca una reina por columna y por fila. `recocido(n, seed, reinicios)` busca una configuraci?n con pocos ataques: `random.Random` crea un generador reproducible, `shuffle` genera estados iniciales, `sample` elige dos columnas para intercambiar y `random` junto con `math.exp` decide si acepta algunos movimientos que empeoran el estado. La temperatura disminuye progresivamente. La funci?n devuelve el mejor estado y su energ?a, aunque no llegue a cero; rechaza `n < 4` con `ValueError`. `sorted` y `assert` verifican la soluci?n obtenida, y `join` dibuja el tablero.

### 7. Resumen de resultados

```python
(OUT/'resumen.json').write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
)
```

`json.dumps` serializa el diccionario de resultados con sangr?a y caracteres Unicode; `Path.write_text` lo guarda en UTF-8. `tolist` convierte la matriz de confusi?n en una lista serializable y `OUT.resolve()` muestra la ruta absoluta de salida. Adem?s de las m?tricas y tama?os de grupos, el resumen incluye los resultados de caballos y reinas.
