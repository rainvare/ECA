# ECA — En Cinco Años

*H-JEPA temporal para anticipar convergencias entre conceptos científicos y tecnológicos.*

## Contenido

| | |
|---|---|
| **Dashboard** | [`docs/index.html`](docs/index.html): investigación, resultados y pronósticos en una página. Se publica con GitHub Pages (Settings → Pages → rama `main`, carpeta `/docs`) |
| **Tres capas** | La web cuenta los hallazgos y tiene un diagnóstico sin código; la librería es el motor para equipos de datos; el servidor MCP (local o remoto con `eca mcp --http` o Docker) lleva la evidencia al asistente de IA de quien decide |
| **Librería `eca`** | [LIBRERIA.md](LIBRERIA.md): proyectá la adopción de IA en tu organización, compará con tu sector, encontrá implementaciones; conecta con la API de IA de tu organización y funciona como servidor MCP |
| **Pronóstico 2030** | [REPORTE_IA_2030.md](REPORTE_IA_2030.md): IA en la investigación por disciplina, con backtests |
| **Implementaciones** | [IMPLEMENTACIONES_IA.md](IMPLEMENTACIONES_IA.md): catálogo por industria (maduras, oportunidades, tempranas) |
| **GitHub** | [RESULTADOS_GITHUB.md](RESULTADOS_GITHUB.md) y [RESULTADOS_LIBRERIAS.md](RESULTADOS_LIBRERIAS.md): qué IA se construye en cada industria |
| **Artículo** | [ARTICULO.md](ARTICULO.md): método, resultados, limitaciones y tres artículos posibles |
| **Cuaderno** | [notebooks/ECA_reproducible.ipynb](notebooks/ECA_reproducible.ipynb): reproduce los resultados principales sin descargar nada |
| **Rigor del H-JEPA** | `python -m tjepa.rigor`: 4 cortes temporales × 3 semillas, bootstrap pareado, Precision@K y ablaciones (`outputs/rigor_resultados.json`) |
| **Robustez** | `python -m tjepa.robustez_medicion --analizar`: IA como herramienta y como objeto de estudio |
| **Explicabilidad** | `python -m tjepa.puentes`: para cada convergencia pronosticada, las disciplinas puente que la impulsan y cuánto se acercó el par |
| **Validación experta** | [validacion/](validacion/INSTRUCCIONES.md): kit a ciegas para que especialistas evalúen las convergencias pronosticadas. La clave de métodos no está en el repositorio (se genera con una semilla privada); solo se publica su huella SHA-256 para verificarla después |
| **Pruebas negativas** | [RESULTADOS_USO_EMPRESAS.md](RESULTADOS_USO_EMPRESAS.md): la investigación no anticipa la adopción empresarial |

```bash
pip install -e ".[mcp]"        # librería eca + servidor MCP
pytest -q tests                # tests
python -m tjepa.construir_dashboard   # regenera docs/index.html
```

El resto de este README documenta el modelo H-JEPA (paquete `tjepa`, requiere `pip install -e ".[investigacion]"`).

Prototipo **no generativo** para predecir qué conceptos científicos o tecnológicos
se van a conectar en los próximos cinco años (el análogo de "imprenta → impresión 3D").
Está pensado para usarse encima del grafo de OpenAlex de **arsmagna**.

## Idea

No reconstruimos el grafo futuro. Predecimos la **representación latente** que
tendrá cada concepto dentro de Δ años y después leemos de ahí qué pares se van a acercar.

```
historia A(t-4..t) ──GCN contexto──> Z ──GRU──> h_i ──predictor(Δ)──> ẑ_i(t+Δ)
grafo A(t+Δ)       ──GCN objetivo (EMA, sin gradiente)──────────────> z̄_i(t+Δ)
pérdida = ||norm(ẑ) − norm(z̄)||²  + VICReg (anti-colapso)
```

- **Horizontes Δ ∈ {1, 3, 5}:** un solo predictor condicionado por horizonte (idea de jerarquía temporal de H-JEPA).
- **Enmascarado:** se descarta el 20% de las aristas del contexto, al estilo I-JEPA.
- **Entradas estructurales:** grado, fuerza y una proyección aleatoria fija de la vecindad. No se usan embeddings de ID, porque con ellos el modelo memorizaba identidades y no aprendía dinámica.
- **Lectura (sonda):** se entrena con los embeddings congelados para predecir enlaces nuevos (regresión logística o GBM).

## Validación: pastcasting sin fugas

Todo se entrena solo con años ≤ cutoff (2017). Después se pregunta qué pares de
conceptos sin conexión en 2017 se conectan en 2018, 2020 o 2022. El modelo nunca vio esos años.

Se reportan AUC y AP sobre todos los enlaces nuevos y sobre los **saltos lejanos**:
pares sin ningún vecino en común en el cutoff, que son el análogo de imprenta → 3D.

## Resultados (datos sintéticos, 3 semillas, media ± desvío)

El generador sintético planta 5 convergencias entre campos lejanos. Cerca del 70%
de los saltos lejanos vienen de esas convergencias, así que hay señal que encontrar.

| Δ = 5 años | AUC | AP | AUC lejanos |
|---|---|---|---|
| Katz (heurística clásica) | 0.937 ± 0.015 | 0.122 | 0.781 ± 0.063 |
| Heurísticas (GBM) | 0.937 ± 0.015 | 0.106 | 0.788 ± 0.047 |
| Tendencia entre campos* | 0.947 ± 0.007 | 0.071 | **0.867 ± 0.068** |
| Embedding actual (sin predictor) | 0.697 ± 0.018 | 0.027 | 0.520 ± 0.061 |
| **JEPA (predicho)** | 0.798 ± 0.012 | 0.055 | 0.578 ± 0.098 |
| JEPA + heurísticas (GBM) | 0.923 ± 0.007 | 0.076 | 0.777 ± 0.061 |

\* Usa las etiquetas de campo verdaderas; con OpenAlex serían los ancestros de nivel 0, más gruesos. Es una cota optimista.

**Lectura honesta:**

1. **El predictor JEPA aprende dinámica real.** Los embeddings predichos superan siempre a los actuales (AUC 0.70 → 0.80, con desvío bajo). El modelo de mundo latente funciona.
2. **No le gana a las heurísticas estructurales.** Katz o Adamic-Adar siguen siendo mejores para la mayoría de los enlaces nuevos, que son cierres locales.
3. **No capta todavía los saltos lejanos.** Con la semilla 0 parecía que sí (0.84 vs 0.76), pero con 3 semillas la ventaja desaparece. Lo que sí los capta es la *tendencia entre campos*: las convergencias son un fenómeno **a nivel campo**, no a nivel nodo.

## H-JEPA de dos niveles (`tjepa/hjepa.py`, `tjepa/hpipeline.py`)

- **Nivel 2, clusters:** los conceptos se agrupan **sin etiquetas** mediante clustering espectral del grafo acumulado hasta el cutoff. La pureza frente a los campos reales fue de 0.98 a 0.99. Cada cluster se representa por su densidad de conexiones con los demás clusters más el pooling de los embeddings de sus conceptos. Un JEPA propio, con una historia de 8 años, predice el latente futuro de cada cluster.
- **Nivel 1, conceptos:** el predictor de cada concepto recibe hacia dónde se mueve su cluster (latente predicho y desplazamiento).
- **Sonda:** usa rasgos de los dos niveles, incluido cuánto se acercan los clusters de i y j según el modelo.

### Resultados H-JEPA (3 semillas, media ± desvío)

| | AUC Δ=3 | AUC lejanos Δ=3 | AUC Δ=5 | AUC lejanos Δ=5 |
|---|---|---|---|---|
| Katz | 0.946 ± 0.013 | 0.835 ± 0.059 | 0.937 ± 0.015 | 0.781 ± 0.063 |
| Heurísticas (GBM) | 0.947 ± 0.009 | 0.829 ± 0.032 | 0.940 ± 0.011 | 0.800 ± 0.029 |
| Tendencia entre clusters (sin etiquetas) | 0.947 ± 0.007 | **0.874 ± 0.071** | 0.944 ± 0.009 | **0.849 ± 0.079** |
| JEPA plano | 0.803 ± 0.013 | 0.593 ± 0.083 | 0.805 ± 0.014 | 0.584 ± 0.093 |
| **H-JEPA** | 0.939 ± 0.010 | 0.821 ± 0.049 | 0.921 ± 0.025 | 0.730 ± 0.064 |
| **H-JEPA + heurísticas** | 0.945 ± 0.008 | 0.846 ± 0.074 | 0.934 ± 0.014 | 0.799 ± 0.063 |

**Lectura:**

- **El nivel de clusters es la mejora clave:** el JEPA pasa de 0.80 a 0.92–0.94 de AUC, y en saltos lejanos de ~0.59 a 0.73–0.82.
- **H-JEPA + heurísticas queda a la par de las mejores heurísticas.** La diferencia está dentro del ruido entre semillas: todavía no las supera.
- **El baseline más simple sigue ganando en saltos lejanos:** el crecimiento de conexiones entre clusters descubiertos, sin ninguna red. Hay que ver si esto se mantiene con datos reales, donde las convergencias no son lineales como en el generador sintético. Ese es el experimento que define si el H-JEPA vale la pena.

## Datos reales: OpenAlex 1995–2025 (`data/openalex_subfields.npz`)

- **252 subcampos** de la taxonomía Topics de OpenAlex, agrupados en 26 campos.
- **Co-ocurrencias anuales:** cuántos trabajos comparten los dos subcampos en cada año, sobre 367 millones de co-ocurrencias en total.
- **Límite de la API:** OpenAlex devuelve como máximo 200 grupos por consulta, así que en los subcampos más conectados se pierden los pares más chicos desde su lado. Como la matriz se simetriza, el par suele recuperarse desde el otro subcampo.
- **Qué cuenta como conexión:** el grafo real es muy denso (el 90% de los pares ya co-ocurrió alguna vez). Por eso dos subcampos se consideran **conectados** cuando, en los últimos 5 años, co-ocurren más de lo esperable por azar (lift ≥ 1, con al menos 20 trabajos). Un enlace nuevo es entonces una **convergencia emergente**.

### Rigor: 4 cortes temporales (ver ARTICULO.md §4.2)

Con cortes 2012, 2015, 2017 y 2019, H-JEPA + heurísticas supera a las heurísticas solas en los
4 (+0,017 a +0,026 de AUC, IC95 por bootstrap por encima de cero). El H-JEPA solo no supera a un
GBM con heurísticas en ningún corte. Ablaciones: los rasgos estructurales y el nivel de grupos
aportan; el enmascarado de aristas no.

### Pastcasting real (cutoff 2017, 3 semillas, media ± desvío)

Más del 90% de las convergencias nuevas son entre campos distintos.

| | AUC Δ=3 | AP Δ=3 | AUC Δ=5 | AP Δ=5 |
|---|---|---|---|---|
| Katz | 0.811 | 0.034 | 0.782 | 0.036 |
| Tendencia entre campos (etiquetas reales) | 0.538 | 0.009 | 0.527 | 0.014 |
| Heurísticas (GBM) | 0.866 ± 0.002 | 0.040 ± 0.001 | 0.850 ± 0.001 | 0.057 ± 0.001 |
| JEPA plano | 0.779 ± 0.017 | 0.029 ± 0.001 | 0.742 ± 0.013 | 0.037 ± 0.000 |
| H-JEPA | 0.818 ± 0.011 | 0.035 ± 0.004 | 0.790 ± 0.005 | 0.044 ± 0.005 |
| **H-JEPA + heurísticas** | **0.876 ± 0.001** | **0.046 ± 0.003** | **0.865 ± 0.003** | **0.059 ± 0.002** |

**Lectura:**

- **El H-JEPA solo supera al JEPA plano y a Katz**, pero no a un GBM con heurísticas.
- **Combinado con heurísticas es el mejor en todos los horizontes.** La ventaja es chica pero estable entre semillas: +0.010 a +0.015 de AUC y hasta +15% de AP a 3 años.
- **La tendencia entre campos, que dominaba en el mundo sintético, no sirve con datos reales** (AUC ≈ 0.53). Las convergencias reales no son movimientos lineales de campos enteros. Esto muestra los límites del generador sintético.
- **Los clusters que descubre el modelo no coinciden con los campos de OpenAlex** (pureza 0.46): agrupa por patrones de conexión, no por disciplina.

### Pronóstico "en cinco años" (`outputs/forecast_2029.csv`)

`python -m tjepa.forecast --last-year 2024 --delta 5 --focus "Artificial Intelligence"`

- **Entrenamiento:** usa todos los años completos hasta 2024 y promedia 3 semillas.
- **Salida:** un ranking de los pares hoy no conectados según su probabilidad de converger hacia 2029.
- **Cómo leer las probabilidades:** sirven para **ordenar**, no como frecuencias calibradas, porque la sonda se entrena con negativos submuestreados.
- **IA como caso particular:** Artificial Intelligence es un hub enorme, así que el lift penaliza muchos de sus pares. Que un par aparezca "no conectado" significa que hoy está por debajo de lo esperable por azar, no que no exista.

## Cómo reproducir con datos reales

```bash
# descarga (~10 min con 20 hilos, con caché reanudable)
python -m tjepa.openalex --email tu@mail.com --years 1995 2025 --workers 20 \
    --out data/openalex_subfields.npz
# pastcasting
python -m tjepa.hpipeline --data data/openalex_subfields.npz --cutoff 2017 --link lift --min-count 20
# pronóstico
python -m tjepa.forecast --last-year 2024 --delta 5 --focus "Artificial Intelligence"
```

`--taxonomy concepts --graph science_graph.json` usa los Concepts legacy, como arsmagna,
pero es mucho más lento: cada consulta devuelve miles de grupos.

## Idea original del segundo nivel

El punto 3 indica qué cambiar. Hay que agregar un **segundo nivel JEPA sobre los
campos**, que prediga el embedding futuro de cada campo agregado (pooling de sus
conceptos) a horizontes más largos. El nivel de nodo después se condiciona con
esa predicción. Así el JEPA aprende la "tendencia entre campos" en lugar de
depender de etiquetas, y puede descubrir convergencias entre agrupamientos que
nadie definió.

## Uso

```bash
pip install torch numpy scikit-learn requests tqdm

# 1) sintético (valida la mecánica, ~1 min en CPU)
python -m tjepa.synthetic --out data/synthetic_s0.npz
python -m tjepa.pipeline --data data/synthetic_s0.npz --cutoff 2017 --steps 3000
python -m tjepa.multiseed          # 3 semillas, ~4 min

# 2) datos reales de OpenAlex (correr en tu máquina, ~25 min, con caché)
python -m tjepa.openalex --email tu@mail.com --level 1 --years 1990 2025 --out data/openalex_l1.npz
python -m tjepa.pipeline --data data/openalex_l1.npz --cutoff 2017 --min-count 50
```

Con datos reales, los conceptos de nivel 1 co-ocurren casi todos entre sí a lo
largo de 36 años. Por eso `--min-count` define desde cuántas co-ocurrencias
acumuladas se considera que "existe" la conexión. Conviene probar varios umbrales,
o pasar a nivel 2, que es más ralo.

## Estructura

```
tjepa/
  model.py      GCN encoder, predictor GRU+horizonte, EMA, VICReg, enmascarado
  pipeline.py   preparación, entrenamiento, heurísticas, sondas, pastcasting
  synthetic.py  mundo sintético con convergencias plantadas
  openalex.py   descarga de co-ocurrencias anuales desde OpenAlex
  hjepa.py      H-JEPA de dos niveles (conceptos + clusters)
  hpipeline.py  entrenamiento y pastcasting del H-JEPA
  forecast.py   pronóstico hacia adelante (ranking de convergencias)
  ai_projection.py  penetración de IA por subcampo: backtests y proyección 2030
  plot_ia.py    gráfico de penetración por campo
  multiseed.py  evaluación con varias semillas
outputs/        resultados en JSON
```

## Licencia

El código se distribuye bajo la [licencia Apache 2.0](LICENSE). Los datos derivados conservan las licencias de sus fuentes: OpenAlex e Innovation Graph (CC0), AIDev (CC-BY-4.0, con atribución a Li, Zhang y Hassan) y Eurostat (reutilización con mención de la fuente).
