# Clasificación exploratoria de búsqueda de tratamiento de salud mental: PCA, agrupamiento y optimización combinatoria

Proyecto final de Inteligencia Artificial  
Diciembre de 2026
## Resumen
Se estudia la asociación entre respuestas de una encuesta de salud mental y la variable binaria de búsqueda de tratamiento mediante regresión logística. El archivo contiene 292.364 registros y 17 columnas; por la repetición de respuestas se trabaja con una muestra reproducible de 5.000 combinaciones únicas de predictores y etiqueta. Los perfiles idénticos de predictores se mantienen en el mismo subconjunto. Con una división aproximada 80/20, la exactitud fue 0,698 y el F1 de la clase positiva 0,692; en 100 divisiones por grupos aproximadamente 50/50, la mediana de exactitud fue 0,694. También se comparan cinco tamaños de PCA, se explora K-means sin etiquetas y se implementan el conteo de caballos y el recocido para reinas. Los resultados son descriptivos, no clínicos ni representativos de una población conocida.


## Introducción y objetivo
La búsqueda de atención en salud mental puede relacionarse con antecedentes, entorno laboral y condiciones percibidas; sin embargo, datos de encuesta no establecen causalidad. El objetivo es construir y evaluar un clasificador reproducible de la respuesta `treatment`, estudiar su estabilidad ante distintas asignaciones y explorar la estructura de los predictores. La relevancia académica reside en practicar validación, representación categórica y análisis crítico de las limitaciones. No se pretende predecir un diagnóstico, recomendar atención o identificar causalmente sus determinantes.

## Datos y características
Se utiliza `Mental Health Dataset.csv`, asociado en los materiales del proyecto a la publicación de Kaggle de Bhavik Jikadara [dataset]. El archivo contiene 292.364 filas y 17 atributos. La documentación local no permite verificar la estrategia original de muestreo ni la independencia entre participantes. La clase `Yes` aparece 147.606 veces y `No` 144.758. Hay 5.202 valores vacíos en `self_employed`; las restantes columnas no presentan vacíos detectados por la lectura. Existen 2.313 duplicados exactos y 194.641 filas adicionales repetidas si se ignora la fecha; esta última cifra no demuestra que se trate de las mismas personas.

`Timestamp` es temporal y se excluye. Los predictores categóricos son `Gender`, `Country`, `Occupation`, `self_employed`, `family_history`, `Days_Indoors`, `Growing_Stress`, `Changes_Habits`, `Mental_Health_History`, `Mood_Swings`, `Coping_Struggles`, `Work_Interest`, `Social_Weakness`, `mental_health_interview` y `care_options`. Algunas variables tienen dos categorías y otras tres o más; aunque algunas respuestas tienen orden natural, se tratan como nominales. La etiqueta `treatment` es binaria: `Yes`=1 y `No`=0. Se utilizan los otros archivos CSV del repositorio únicamente como material independiente, pues describen indicadores agregados y no se dispone de una clave para unirlos a los registros individuales.

Los autorreportes pueden contener errores y reflejar sesgos de selección o diferencias de acceso a servicios. Las categorías de género disponibles son limitadas. Variables como opciones de atención podrían estar relacionadas temporalmente con el propio tratamiento: sin cronología conocida, la evaluación no establece capacidad prospectiva.

## Metodología
### Preparación y particiones
Se elimina `Timestamp` y se deduplican combinaciones de predictores y etiqueta. Para contener el costo de 100 entrenamientos se selecciona, con semilla 42, una muestra de 5.000 combinaciones; contiene 2.585 etiquetas negativas y 2.415 positivas, y 4.957 perfiles únicos de predictores. Una combinación idéntica de predictores puede tener etiquetas distintas: todas sus filas se asignan al mismo lado de cada división. Esto evita compartir perfiles exactos entre entrenamiento y prueba, aunque no identifica participantes ni evita similitudes parciales. La selección por grupos no es estratificada y las proporciones por fila son aproximadas.

Los vacíos se representan mediante una categoría explícita; las variables se convierten con codificación *one-hot* y sus columnas se estandarizan. Codificador y escalador se ajustan exclusivamente con entrenamiento, y las categorías nuevas en prueba se ignoran. No se usa SMOTE: las clases de la muestra son similares en tamaño y crear observaciones sintéticas no resuelve los problemas de procedencia y dependencia. Para cada partición se vuelve a ajustar el proceso completo.

### Clasificador y métricas
Se elige regresión logística regularizada: es una referencia interpretable para una respuesta binaria y maneja variables codificadas sin el costo de un núcleo no lineal sobre un conjunto grande. Su forma es $P(Y=1\mid x)=\sigma(w^Tx+b)$, con $\sigma(z)=1/(1+e^{-z})$; los coeficientes se estiman mediante pérdida logística penalizada [cox]. Los coeficientes reflejan asociaciones condicionadas al modelo y no efectos causales. Se utiliza el umbral predeterminado 0,5, sin calibración clínica ni ajuste de hiperparámetros.

Para verdaderos positivos $VP$, falsos positivos $FP$, verdaderos negativos $VN$ y falsos negativos $FN$, se calculan exactitud $(VP+VN)/N$, precisión $VP/(VP+FP)$, sensibilidad $VP/(VP+FN)$ y $F_1=2VP/(2VP+FP+FN)$. La primera ejecución usa una división por grupos cercana a 80/20; luego se repite el ajuste en 100 divisiones por grupos cercanas a 50/50, con semillas 1 a 100. La mediana resume variación descriptiva: las pruebas se solapan y no constituyen 100 muestras independientes.

### Componentes principales
Para una matriz centrada $X$, la covarianza es $\Sigma=X^TX/(n-1)$. Sus vectores propios ordenados por valores propios definen las direcciones de máxima varianza; si $X=USV^T$, entonces $\lambda_j=s_j^2/(n-1)$. PCA proyecta sobre las primeras $k$ columnas de $V$ y conserva la fracción $\sum_{j=1}^k\lambda_j/\sum_j\lambda_j$ [pca]. Se prueban $k=12,10,9,5,3$ con la misma división 80/20. PCA se ajusta solo sobre entrenamiento, después de codificación y escalado. Maximizar varianza no garantiza conservar información discriminativa; estandarizar dummies también da peso elevado a categorías raras.

### Agrupamiento y problemas combinatorios
K-means minimiza $\sum_{j=1}^{K}\sum_{x_i\in C_j}\|x_i-\mu_j\|^2$ alternando asignaciones y centroides. Se comparan valores de $K$ entre 2 y 6, sin incluir la etiqueta. La silueta de cada observación, $(b-a)/\max(a,b)$, compara distancia interna $a$ con distancia al grupo vecino $b$ [silhouette]. Se calcula sobre una muestra fija de hasta 2.000 perfiles. Su valor depende de la representación y de la distancia elegida.

Dos caballos se atacan si las diferencias absolutas de sus coordenadas son $(1,2)$ o $(2,1)$. Para dos piezas en un tablero $n\times n$, las posiciones no atacantes son $\binom{n^2}{2}-4(n-1)(n-2)$ para $n\geq 2$. Para $k$ caballos arbitrarios se usa una enumeración exacta con poda que evita contar permutaciones de la misma combinación. Su costo es exponencial.

Para $n$ reinas se representa una solución como una permutación de filas, una por columna. La energía cuenta pares en diagonales comunes. Se intercambian dos filas y se acepta una mejora o, si $\Delta E>0$, una transición con probabilidad $e^{-\Delta E/T}$. El enfriamiento geométrico y los reinicios implementan recocido simulado [annealing]; es heurístico y no garantiza encontrar una solución en tiempo finito.

## Resultados y discusión
### Clasificación
La división inicial contiene 3.996 perfiles etiquetados en entrenamiento y 1.004 en prueba. La matriz, con filas reales `No`/`Yes` y columnas predichas en el mismo orden, es
$$
\begin{pmatrix}360&167\\136&341\end{pmatrix}.
$$
Por tanto, 136 respuestas positivas no fueron detectadas y 167 negativas fueron clasificadas como positivas. La exactitud es 0,698, precisión 0,671, sensibilidad 0,715 y $F_1$ 0,692. El porcentaje de la clase mayoritaria en esta prueba es 527/1004 = 0,525, por lo que el clasificador supera esa referencia trivial en esta división. Ello no establece utilidad clínica ni validez fuera de la muestra.

Las medianas de las 100 divisiones 50/50 son 0,694 para exactitud, 0,679 para precisión, 0,692 para sensibilidad y 0,685 para $F_1$. Las particiones agrupadas son aproximadamente equilibradas por tamaño de grupo, no necesariamente por fila o clase. Estas medianas no son una evaluación externa y no se debe interpretar su proximidad a la ejecución inicial como una garantía de generalización.

### Comparación con PCA
**Resultados en la misma prueba aproximada 20%.**

| Componentes | Varianza | Exactitud | $F_1$ |
|?-|?-:|?-:|?-:|
| Sin PCA | ? | 0,698 | 0,692 |
| 12 | 0,301 | 0,634 | 0,606 |
| 10 | 0,259 | 0,625 | 0,594 |
| 9 | 0,237 | 0,624 | 0,594 |
| 5 | 0,145 | 0,622 | 0,590 |
| 3 | 0,094 | 0,625 | 0,596 |
Las cinco representaciones reducidas rinden menos que el modelo sin PCA en esta división. Doce componentes conservan aproximadamente 30,1% de la varianza estandarizada, no los valores ilustrativos de la guía. La relación entre número de componentes y exactitud no es estrictamente monótona. Comparar modelos sobre la misma prueba facilita la lectura, pero seleccionar el mejor con esa prueba introduciría optimismo; sería necesaria otra prueba reservada.

### Agrupamiento y optimización
Las siluetas para $K=2,3,4,5,6$ fueron respectivamente 0,036, 0,012, 0,016, 0,024 y 0,026. El mayor valor corresponde a $K=2$, con 2.458 y 2.542 perfiles, pero su cercanía a cero indica separación débil según esta geometría. Los perfiles por categoría se muestran en el cuaderno; no justifican asignar nombres clínicos a los grupos.

El conteo exacto produce 276 configuraciones para tres caballos en un tablero $4\times4$ y 1.680 para dos en $8\times8$; la fórmula de dos caballos se contrasta mediante enumeración en tableros pequeños. Para ocho reinas, con filas numeradas desde cero por columna, el recocido encontró $(6,1,3,0,7,4,2,5)$ con energía cero. El resultado se verifica contando los conflictos diagonales y comprobando la permutación de filas.

## Conclusiones
La regresión logística obtuvo un desempeño moderado en perfiles reservados, y las 100 particiones presentan una mediana cercana al resultado inicial. PCA con las dimensiones ensayadas redujo el desempeño y la agrupación tuvo escasa separación. Estas observaciones dependen de una muestra fija, de respuestas autorreportadas y de una procedencia cuya representatividad no está establecida. Deduplicar y dividir por perfil evita una forma de fuga, pero no garantiza independencia de personas, no evita información posterior al resultado ni elimina sesgos. Como trabajo futuro se propone verificar el origen y la cronología, reservar datos externos por participante o periodo, estudiar calibración y desempeño por subgrupos, y comparar modelos sin usar la prueba final para elegirlos.

## Referencias
- [dataset] B. Jikadara, ?Mental Health Dataset,? Kaggle. <https://www.kaggle.com/datasets/bhavikjikadara/mental-health-dataset> (enlace indicado en los materiales del proyecto).
- [cox] D. R. Cox, ?The Regression Analysis of Binary Sequences,? *Journal of the Royal Statistical Society: Series B*, vol. 20, pp. 215?232, 1958. DOI: [10.1111/j.2517-6161.1958.tb00292.x](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x).
- [pca] I. T. Jolliffe y J. Cadima, ?Principal component analysis: a review and recent developments,? *Philosophical Transactions of the Royal Society A*, 374, 20150202, 2016. DOI: [10.1098/rsta.2015.0202](https://doi.org/10.1098/rsta.2015.0202).
- [silhouette] P. J. Rousseeuw, ?Silhouettes: a graphical aid to the interpretation and validation of cluster analysis,? *Journal of Computational and Applied Mathematics*, 20, 53?65, 1987. DOI: [10.1016/0377-0427(87)90125-7](https://doi.org/10.1016/0377-0427(87)90125-7).
- [annealing] S. Kirkpatrick, C. D. Gelatt y M. P. Vecchi, ?Optimization by Simulated Annealing,? *Science*, 220, 671?680, 1983. DOI: [10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671).
