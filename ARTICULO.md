# ECA: anticipar la difusión de la IA con modelos no generativos validados contra el pasado

*Inteligencia tecnológica y prospectiva estratégica. Borrador de artículo, diciembre de 2026.*

## Resumen

ECA ("En Cinco Años") estima hacia dónde se va a difundir la inteligencia artificial en los
próximos cinco años. Combina tres fuentes que miden cosas distintas: la ciencia (OpenAlex,
1995–2025), el desarrollo de software (7,7 millones de pull requests de agentes de código en
GitHub, 2025–2026) y la adopción empresarial (Eurostat, 2021–2025). Todos los modelos son no
generativos y se validan proyectando el pasado con datos que no vieron.

Resultados principales:

1. **Ciencia.** La proporción de trabajos científicos con IA pasaría de 2,6% en 2025 a un
   escenario central cercano al 5% en 2030, con un rango del 80% de 3% a 12%. La curva S por
   disciplina erró un 27% (mediana) de 2020 a 2025, contra 47% de la persistencia, pero no le
   ganó a la persistencia de 2015 a 2020. El crecimiento se mantiene si solo se cuenta la IA
   usada como herramienta dentro de cada disciplina.
2. **Convergencias.** Un H-JEPA temporal de dos niveles sobre el grafo de co-ocurrencias de
   252 subcampos, combinado con heurísticas clásicas, mejora la AUC frente a las heurísticas
   solas en 4 de 4 cortes temporales (+0,017 a +0,026, intervalos del 95% por encima de cero).
   Solo, el H-JEPA no supera a un GBM con heurísticas en ningún corte.
3. **Transferencia.** La IA en la investigación de un sector no anticipa su adopción
   empresarial (ρ = 0,22, p = 0,18) y la relación se debilita cuanto más atrás se mira. El
   cuello de botella de la difusión no parece estar en la producción de conocimiento.
4. **Desarrollo.** Cerca de 1 de cada 5 proyectos con agentes de código pone IA en el producto.
   Las diferencias entre industrias son estables y dos mediciones independientes las ordenan
   casi igual (ρ = 0,78).

Junto con el análisis se publica `eca`, una librería y servidor MCP para que una organización
proyecte su propia adopción con el mismo método.

## 1. Motivación y posicionamiento

La imprenta empezó reproduciendo textos y, siglos después, el mismo principio terminó
imprimiendo objetos en tres dimensiones. Las convergencias tecnológicas importantes se ven
con claridad solo cuando ya ocurrieron. ECA se pregunta si se pueden anticipar con cinco años
de ventaja y con evidencia verificable.

El trabajo se ubica en la **inteligencia tecnológica y prospectiva estratégica**
(*technology intelligence and strategic foresight*): la tradición que usa bibliometría,
patentes y redes de conocimiento para detectar tecnologías emergentes. Sus aportes son:

- tratar la predicción de convergencias como predicción de enlaces en un grafo temporal, con un
  modelo de mundo latente (JEPA) en lugar de un modelo generativo;
- exigir validación retrospectiva sistemática (*pastcasting*) con varios cortes temporales,
  intervalos por bootstrap y ablaciones;
- reportar las pruebas negativas y las limitaciones con el mismo peso que los hallazgos;
- unir tres capas del ciclo de difusión (ciencia, desarrollo, empresas) y medir dónde se corta.

## 2. Datos

| Fuente | Qué mide | Cobertura | Licencia |
|---|---|---|---|
| OpenAlex Topics | Co-ocurrencias entre 252 subcampos y trabajos por subcampo | 1995–2025, 367 M de co-ocurrencias | CC0 |
| Eurostat `isoc_eb_ain2` | % de empresas (10+ empleados) con alguna tecnología de IA | 2021, 2023–2025, 36 países, 39 sectores | Eurostat |
| AIDev v5 (Li, Zhang y Hassan) | PRs hechos por agentes de código en repositorios públicos | may-2025 a mar-2026, 7,7 M PRs, 957 mil repos | CC-BY-4.0 |
| GitHub Innovation Graph | Actividad de desarrollo por país y lenguaje | 2020–2025 | CC0 |

**Sobre las cifras de subcampos.** La taxonomía de OpenAlex tiene 252 subcampos. El grafo usa
los 252; las proyecciones por disciplina usan los 248 con datos suficientes en los backtests, y
el explorador de la web muestra los 245 con al menos 1.000 trabajos en 2025, sin contar la IA misma.

## 3. Métodos

### 3.1 Penetración de la IA por disciplina

Para cada subcampo X y año t, la penetración es la proporción de trabajos de X que tienen el
subcampo *Artificial Intelligence* entre sus temas. Una curva S logística es una recta en
escala logit, de modo que proyectar la curva S equivale a extender la pendiente logit de los
últimos cinco años. Se compararon persistencia, curva S, curva S amortiguada y dos GBM
(con y sin rasgos del H-JEPA). El rango de 2030 se arma con los cuantiles 10 y 90 de los
errores observados en los backtests, en escala logit (−0,55 y +1,15).

**Robustez de la medición.** "Tener IA entre los temas" mezcla dos fenómenos. Se descargaron
dos medidas alternativas por subcampo y año:

- *IA como herramienta*: el tema principal del trabajo es X y la IA aparece como tema secundario;
- *IA como objeto*: el tema principal es la IA y el trabajo toca X.

### 3.2 Convergencias: H-JEPA temporal sobre el grafo de la ciencia

Dos subcampos están **conectados** en el año t si en los cinco años previos co-ocurren más de lo
esperable por azar (lift ≥ 1, con al menos 20 trabajos). Una **convergencia** es un par sin
conexión que se conecta Δ años después. El grafo real es denso (el 90% de los pares ya
co-ocurrió alguna vez), por eso se usa el lift y no la mera co-ocurrencia.

Arquitectura (ver `tjepa/hjepa.py`):

1. Encoder de contexto GCN sobre rasgos estructurales (grado, fuerza y una proyección aleatoria
   fija de la vecindad), con 20% de las aristas enmascaradas en entrenamiento.
2. Nivel 2: grupos de disciplinas descubiertos por clustering espectral, sin etiquetas.
3. Memoria temporal: GRU sobre 5 años por disciplina y 8 por grupo.
4. Predictor condicionado por el horizonte Δ ∈ {1, 3, 5}: primero el latente del grupo y,
   con esa información, el de cada disciplina.
5. Objetivo: el latente real del año futuro, calculado por una copia del encoder actualizada por
   promedio móvil (EMA), sin gradiente. Pérdida de distancia en el espacio latente más VICReg.
6. Sonda: un GBM sobre los latentes congelados predice qué pares se conectan, solo o combinado
   con heurísticas clásicas (vecinos comunes, Adamic-Adar, Jaccard, Katz, *preferential attachment*).

**Protocolo de evaluación.** Para cada corte c ∈ {2012, 2015, 2017, 2019} se entrena solo con
años ≤ c y se evalúan los pares sin conexión en c que se conectan en c + 5. Tres semillas por
corte. Métricas: AUC, AP y Precision@K (K = 10, 50, 100). Las diferencias de AUC entre métodos
tienen intervalos del 95% por bootstrap pareado y estratificado sobre los mismos pares (1.000
réplicas). Ablaciones en el corte 2017: sin enmascarado, con identidades en lugar de rasgos
estructurales y sin el nivel de grupos (JEPA plano).

### 3.3 Adopción empresarial y desarrollo

- **Prueba de anticipación:** correlación de Spearman entre la penetración de la IA en la
  investigación vinculada a cada sector (en 2010, 2015, 2020 y 2024) y el % de empresas del
  sector que usan IA en 2025. Prueba de permutación.
- **GitHub:** cada repositorio de AIDev se asignó a una industria por reglas de palabras clave
  (precisión estimada ~84% en una muestra revisada) y se midió si pone IA en el producto por dos
  vías: títulos de los PRs y librerías declaradas en los manifiestos. Los cruces industria × tipo
  de IA usan suavizado bayesiano empírico (20 repositorios ficticios con la tasa global) para que
  las industrias con pocos repositorios no exageren.

## 4. Resultados

### 4.1 La IA en la ciencia hacia 2030

| | 2015 | 2020 | 2025 | 2030 central | Rango 80% | Error 2020→2025 |
|---|---|---|---|---|---|---|
| Cualquier mención (principal) | 1,2% | 1,7% | 2,7% | 5,2% | 3,2–12,4% | 27% |
| IA como herramienta | 1,2% | 1,5% | 2,4% | 5,5% | 3,5–12,3% | 38% |
| IA como objeto | 1,1% | 1,4% | 2,2% | 3,9% | 2,5–9,4% | 41% |

*Promedios ponderados por trabajos sobre 245 subcampos. La web y el reporte usan dos cifras
vecinas: 2,6% para 2025 es la serie global sobre todos los trabajos, y 5,0% (rango 3,1–11,9%)
para 2030 es el agregado de las proyecciones de las 248 disciplinas del backtest. Las
diferencias de una décima vienen de qué disciplinas entran en el promedio.*

El orden de las disciplinas en 2030 coincide entre definiciones (ρ = 0,94 entre cualquier
mención y herramienta), y algo menos el orden de crecimiento (ρ = 0,80). La conclusión de que
la IA sigue difundiéndose dentro de las disciplinas no depende de contar los trabajos cuyo
centro es la IA.

Backtests (error relativo mediano por disciplina):

| | 2015→2020 | 2020→2025 |
|---|---|---|
| Persistencia | **36%** | 47% |
| Curva S | 40% | **27%** |
| Curva S amortiguada | 36% | 34% |
| GBM de trayectoria | 41% | 51% |
| GBM + H-JEPA | 39% | 44% |

La curva S acierta cuando la difusión acelera y falla cuando está quieta. Ningún modelo aprendido
le ganó: el H-JEPA no mejora la proyección de la penetración.

### 4.2 Convergencias

AUC por corte (media de 3 semillas; azar = 0,5; ~1% de los pares candidatos converge):

| | 2012→2017 | 2015→2020 | 2017→2022 | 2019→2024 |
|---|---|---|---|---|
| Katz | 0,821 | 0,811 | 0,782 | 0,759 |
| Heurísticas (GBM) | 0,865 | 0,856 | 0,850 | 0,838 |
| H-JEPA | 0,774 | 0,796 | 0,786 | 0,794 |
| **H-JEPA + heurísticas** | **0,875** | **0,876** | **0,862** | **0,851** |

Diferencias de AUC con intervalo del 95% (bootstrap pareado):

| | 2012→2017 | 2015→2020 | 2017→2022 | 2019→2024 |
|---|---|---|---|---|
| H-JEPA + heur. − Heurísticas | +0,018 [+0,011, +0,026] | +0,026 [+0,017, +0,036] | +0,017 [+0,008, +0,025] | +0,018 [+0,010, +0,026] |
| H-JEPA − Katz | −0,008 [−0,029, +0,014] | +0,019 [−0,004, +0,042] | +0,031 [+0,006, +0,056] | +0,064 [+0,043, +0,087] |
| H-JEPA − Heurísticas | −0,053 [−0,075, −0,032] | −0,028 [−0,050, −0,004] | −0,039 [−0,062, −0,018] | −0,015 [−0,035, +0,002] |

Precision@50 (proporción de las 50 primeras predicciones que convergieron de verdad; azar ≈ 1%):

| | 2012 | 2015 | 2017 | 2019 |
|---|---|---|---|---|
| Katz | 10% | 14% | 6% | 8% |
| Heurísticas (GBM) | 6% | 10% | 10% | 6% |
| H-JEPA | 16% | 8% | 8% | 2% |
| H-JEPA + heurísticas | 16% | 12% | 16% | 2% |

Ablaciones (corte 2017, AUC media de 3 semillas):

| Variante | H-JEPA solo | H-JEPA + heurísticas |
|---|---|---|
| Completo | 0,786 | 0,862 |
| Sin enmascarado | 0,796 | 0,864 |
| Identidades en lugar de rasgos estructurales | 0,729 | 0,862 |
| Sin nivel de grupos (JEPA plano) | 0,742 | 0,860 |

Los dos componentes que importan son los rasgos estructurales (−0,056 sin ellos) y el nivel de
grupos (−0,044). El enmascarado de aristas no ayuda en este corte (+0,010 sin él) y es candidato
a eliminarse. Combinado con heurísticas, ninguna ablación cambia la AUC de forma apreciable.

**Explicabilidad.** Cada convergencia pronosticada se acompaña de sus disciplinas puente: las
conectadas con ambas cuyo vínculo se viene fortaleciendo (`tjepa/puentes.py`). Por ejemplo,
química analítica ↔ microbiología aplicada se acercan vía catálisis y espectroscopía. Esto no
explica al modelo por dentro, pero da una hipótesis verificable por especialistas.

**Lectura.** La mejora de combinar el H-JEPA con heurísticas es pequeña pero aparece en los
cuatro cortes con intervalos que excluyen el cero: las representaciones jerárquicas aportan
información que las heurísticas no tienen. El H-JEPA solo es peor que un GBM con heurísticas, y
su ventaja sobre Katz crece en los cortes recientes, cuando Katz se degrada. En las primeras
predicciones (Precision@K) la ventaja es inestable y desaparece en 2019. La evidencia es de
información complementaria, no de superioridad del H-JEPA.

### 4.3 La transferencia es el cuello de botella

| Investigación en | ρ con uso empresarial 2025 | p |
|---|---|---|
| 2024 | 0,22 | 0,18 |
| 2020 | 0,12 | 0,34 |
| 2015 | 0,07 | 0,44 |
| 2010 | 0,04 | 0,53 |

Si la investigación anticipara la adopción, la correlación debería ser mayor con rezagos más
largos. Pasa lo contrario. La actividad de desarrollo en GitHub se relaciona algo más con el uso
empresarial (ρ = 0,45, p ≈ 0,09, 11 sectores), sin alcanzar significación. Entre 2023 y 2025 las
empresas europeas con IA pasaron de 8% a 20%, un cambio de régimen que ningún modelo anticipó.

### 4.4 Qué IA se construye en cada industria

Cerca del 20% de los proyectos con agentes de código pone IA en el producto, con diferencias
estables entre industrias (ciencia, recursos humanos, legal y energía arriba; videojuegos,
comercio y logística abajo). La proporción no cambió en 11 cohortes mensuales y suponer que nada
cambia le ganó a la tendencia en 5 de 6 familias de librerías. Con eso se armó un catálogo de 18
implementaciones posibles por industria, cada una con su evidencia (ver IMPLEMENTACIONES_IA.md).

## 5. Limitaciones

- **Qué es una convergencia.** Se mide como co-ocurrencia por encima del azar en una taxonomía
  generada automáticamente. Falta validar con especialistas (se publica un kit de validación a
  ciegas en `validacion/`) y con citas cruzadas.
- **Cambios de régimen.** Ningún modelo anticipó la aceleración posterior a 2020. Si ocurre otro
  salto, las proyecciones lo van a subestimar; si la difusión se frena, la curva S va a sobreestimar.
- **Techo de la curva S.** La escala logit sobre proporciones supone un techo del 100%. En
  disciplinas donde el techo real es menor (odontología, veterinaria), la logit estándar y una
  logística con K < 1 son casi indistinguibles mientras la penetración está entre 2% y 10%, y fijar
  el techo evita estimar K con datos que todavía no lo identifican. Si una disciplina se acerca a su
  techo real, la proyección la va a sobreestimar.
- **Muestras sesgadas.** AIDev contiene solo repositorios públicos que ya usan agentes de código, en
  una ventana de 11 meses. Eurostat mide uso declarado por empresas de 10 o más empleados.
- **Clasificación por palabras clave.** Precisión ~84%; los errores no se distribuyen al azar entre
  industrias.
- **Calibración.** Los puntajes de convergencia ordenan pero no son probabilidades.
- **Costo y beneficio del H-JEPA.** Su aporte es pequeño frente a su complejidad. Una alternativa
  más simple (heurísticas más tendencia entre grupos) podría capturar una parte.

## 6. Trabajo futuro: tres artículos

1. **Pastcasting de convergencias científicas con modelos de mundo latente** (métodos). El H-JEPA
   temporal, el protocolo de cortes múltiples y las ablaciones, con la validación experta a ciegas
   y citas cruzadas como verdad alternativa. Destino: venues de *graph learning* o
   *scientometrics*.
2. **La IA en la ciencia hacia 2030: difusión por disciplina con intervalos empíricos**
   (cienciometría). Las tres definiciones de IA, las curvas S y una extensión con modelos
   jerárquicos bayesianos para disciplinas con poca historia.
3. **De la investigación a la empresa: dónde se corta la difusión de la IA** (economía de la
   innovación y prospectiva). La prueba negativa ciencia → empresas, el papel intermedio del
   desarrollo de software y una serie más larga de GitHub para separar ciclo de tendencia.

## Reproducibilidad

Todo el código, los datos agregados y los resultados están en el repositorio (Apache 2.0).

```bash
pip install -e ".[investigacion]"
python -m tjepa.ai_projection          # proyección 2030 y backtests
python -m tjepa.robustez_medicion --analizar
python -m tjepa.rigor --fase cortes && python -m tjepa.rigor --fase ablaciones && python -m tjepa.rigor --fase resumen
python -m tjepa.kit_validacion --top 25
```

El cuaderno `notebooks/ECA_reproducible.ipynb` recorre los resultados principales sin descargar
nada.
