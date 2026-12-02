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
