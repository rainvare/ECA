# IA en el producto medida por librerías

> **Estado:** prueba en la rama `uso-empresas`. Complementa `RESULTADOS_GITHUB.md`.

## Qué se midió

En vez de inferir la IA a partir de los títulos de los PR, se leyeron las **dependencias que cada
repositorio declara**. Para los 23.400 repos con industria identificada y una muestra de
referencia de 6.000 repos sin industria, se descargaron desde GitHub (rama por defecto,
diciembre de 2026) `package.json`, `requirements.txt` y `pyproject.toml` (en la raíz) y
`backend/requirements.txt` y `frontend/package.json`.

- **Repos con al menos un manifiesto:** 13.920 (47%). El resto usa otros lenguajes, guarda los manifiestos en otras carpetas o ya no existe.
- **Librerías de IA en 5 familias** (`LIBRERIAS` en `tjepa/github_librerias.py`):
  - **API de modelos de lenguaje:** SDKs de OpenAI, Google, Mistral, Cohere y otros proveedores, Ollama, LiteLLM, Vercel AI SDK.
  - **Orquestación y agentes:** LangChain, LlamaIndex, CrewAI, AutoGen, MCP y otras.
  - **RAG y bases vectoriales:** Chroma, Pinecone, Qdrant, FAISS, pgvector, sentence-transformers y otras.
  - **ML clásico y deep learning:** PyTorch, TensorFlow, scikit-learn, XGBoost, transformers y otras.
  - **Visión y voz:** OpenCV, Ultralytics, MediaPipe, Whisper, OCR, ElevenLabs y otras.

## Resultados

![Librerías de IA por industria](outputs/librerias_cruces.png)

### 1. Cuánta IA hay dentro del producto

- **Las librerías detectan más del doble de IA que los títulos:** el 20% de los repos con industria y el 24% de la referencia declaran al menos una librería de IA, contra ~9% con títulos.
- **Los dos métodos ordenan las industrias de forma muy parecida** (Spearman 0,78), así que el ranking es robusto.
- **Más IA en el producto:** ciencia (36%), empleo y RR. HH. (35%), legal (32%, con solo 38 repos), industria y manufactura (29%), energía (29%), finanzas (28%), salud (25%) y agro y alimentos (25%).
- **Menos:** comercio (10%) y videojuegos (9%).

### 2. Qué tipo de IA usa cada industria (cruces distintivos)

| Industria | Familia característica | % de sus repos con IA | Lift |
|---|---|---|---|
| Ciencia e investigación | ML clásico y deep learning | 72% | 2,5 |
| Industria y manufactura | Visión y voz | 43% | 2,7 |
| Industria y manufactura | ML clásico y deep learning | 46% | 1,6 |
| Energía y clima | ML clásico y deep learning | 50% | 1,7 |
| Finanzas y seguros | ML clásico y deep learning | 42% | 1,4 |
| Empleo y RR. HH. | RAG y bases vectoriales | 24% | 1,9 |
| Turismo y viajes | Orquestación y agentes | 29% | 1,9 |
| Deporte y bienestar | Orquestación y agentes | 24% | 1,6 |
| Medios y entretenimiento | Visión y voz | 26% | 1,6 |
| Agro y alimentos | Visión y voz | 23% | 1,5 |
| Cripto y web3 | Orquestación y agentes | 22% | 1,4 |
| Legal | API de modelos de lenguaje | 83% | 1,3 |

Aparecen **dos tipos de IA**:

- **IA predictiva y perceptiva** (ML, visión): en ciencia, industria, energía, finanzas y agro, donde hay datos numéricos o físicos.
- **IA generativa y de lenguaje** (APIs de LLM, RAG, agentes): en RR. HH. (búsqueda de candidatos y CV), legal (documentos), turismo y bienestar (asistentes que planifican).

Esto confirma lo que mostraban los títulos, con una medida más directa.

### 3. Evolución por cohortes y proyección

Los repos se agruparon según el mes de su primer PR de agente. La proporción que declara
librerías de IA es **plana**: 20–22% en cada cohorte entre junio de 2025 y marzo de 2026.
Las APIs de LLM se mantienen entre 11% y 14%; la orquestación y el RAG, entre 2% y 4%.

**Backtest** (ajuste con las cohortes de mayo a octubre de 2025 y predicción de noviembre de 2025 a marzo de 2026). El error mediano en escala log:

| Familia | Persistencia | Tendencia |
|---|---|---|
| **Alguna librería de IA** | **0,05** | 0,21 |
| API de modelos de lenguaje | **0,10** | 0,35 |
| Orquestación y agentes | **0,28** | 0,95 |
| RAG y bases vectoriales | **0,26** | 0,55 |
| ML clásico y deep learning | 0,30 | **0,09** |
| Visión y voz | **0,08** | 0,45 |

**Persistencia gana en 5 de 6 familias.** Solo en ML/deep learning la tendencia funcionó, y
esa tendencia es levemente **descendente**: los proyectos nuevos usan proporcionalmente
menos ML clásico que los primeros. La única familia con tendencia positiva en todo el
período es visión y voz (+28% anualizado), pero no pasa el backtest.

**Proyección validada:** entre los proyectos que adoptan agentes de código, **la proporción
que pone IA dentro del producto no está creciendo**. Se mantiene en ~1 de cada 5, con
diferencias estables entre industrias. Lo que crece es el **volumen** de proyectos, no la
proporción.

### 4. Relación con el uso en empresas (Eurostat 2025)

En los 11 sectores con equivalente NACE: ρ = 0,19 (p ≈ 0,30) para cualquier librería de IA
y ρ = 0,31 (p ≈ 0,17) para las APIs de LLM. Ninguna es significativa, y ambas son más bajas
que la medida por títulos (0,45). Lo que construyen los desarrolladores en GitHub y lo que
usan las empresas europeas siguen caminos distintos.

## Limitaciones

- **Estado actual de cada repo** (diciembre de 2026), no la fecha en que se agregó la librería. La dimensión temporal viene de la cohorte, no del momento de adopción.
- **Solo Python y JavaScript/TypeScript**, y solo esas cinco rutas de archivo.
- **Declarar una librería no garantiza usarla** en producción.
- **Industrias chicas:** legal (38 repos), inmobiliario (33) y energía (70) tienen intervalos amplios.

## Reproducir

```bash
python -m tjepa.github_librerias            # descarga de manifiestos (≈8 min)
python -m tjepa.github_librerias_analisis   # tasas, cruces, cohortes y backtest
python -m tjepa.plot_librerias              # gráfico
```
