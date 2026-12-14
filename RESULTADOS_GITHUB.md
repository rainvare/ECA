# Cruces IA × industria en GitHub y proyección de aplicación

> **Estado:** prueba en la rama `uso-empresas`. Complementa `RESULTADOS_USO_EMPRESAS.md`.

## Pregunta

¿En qué industrias se está construyendo software con IA dentro del producto, qué tipo de
aplicación se construye en cada una y se puede proyectar cómo va a evolucionar?

## Datos

- **AIDev v5** ([hao-li/AIDev](https://huggingface.co/datasets/hao-li/AIDev), CC-BY-4.0; Li, Zhang y Hassan, 2026):
  7,7 millones de PRs abiertos por seis agentes de código comerciales en 957 mil repositorios públicos, hasta el 31/03/2026. Se usaron el título,
  la fecha, el repositorio y el estado. Los derivados están en `data/github/aidev_*.parquet`.
- **GitHub Innovation Graph** (CC0): desarrolladores por topic, país y trimestre, de 2020 al
  segundo trimestre de 2026 (`data/github/topics.csv`, `developers.csv`).
- **Eurostat** `isoc_eb_ain2`, para comparar con el uso en empresas.

## Método

- **Clasificación por repositorio** (`tjepa/github_cruces.py`), no generativa y reproducible. Se aplican expresiones regulares al nombre del repo y a sus primeros 40 títulos de PR, y se obtienen tres cosas:
  - **Industria** (19 categorías): requiere **al menos 2 palabras clave distintas**.
  - **IA en el producto**: el repo construye funciones de IA (LLM, RAG, visión, voz, predicción...), que es distinto de "usar un agente para programar".
  - **Tipo de aplicación** (7 categorías).
- **Validación manual:** se revisaron 3 rondas de muestras. La precisión pasó de 64% a ~84% tras corregir palabras ambiguas ("railway" es una plataforma de hosting, "streaming" y "tenant" son términos técnicos, "court" aparecía en básquet, "exam" atrapaba "example"). En las industrias corregidas, el último control acertó 18 de 20.
- **Cobertura:** **23.400 repositorios** con industria identificada (2,4% del total), porque la mayoría de los títulos de PR son genéricos ("fix bug", "add tests"). Es una muestra de los repos con dominio explícito, no del universo.
- **Medida de cruce:** **lift**, es decir, cuánto más frecuente es una aplicación en una industria que en el promedio de repos con IA.

## Resultados

![Cruces IA × industria](outputs/github_cruces.png)

### 1. Qué industrias construyen IA en el producto

El promedio es **9–10%** de los repos con industria identificada, con mucha variación entre industrias:

- **Por encima del promedio:** energía y clima (16%), ciencia (14%), empleo y RR. HH. (13%), finanzas (11%) y legal (10%).
- **Por debajo:** videojuegos (3%), comercio (3%) y logística (6%). En estas industrias los agentes se usan para construir software, pero rara vez para poner IA dentro del producto.

### 2. Cruces distintivos (lift ≥ 1,5 y al menos 10 repos)

| Industria | Aplicación característica | % de sus repos con IA | Lift |
|---|---|---|---|
| Energía y clima | Predicción y analítica | 73% | 2,6 |
| Marketing y ventas | Generación de contenido | 18% | 2,9 |
| Marketing y ventas | Asistente / chatbot | 38% | 1,7 |
| Medios y entretenimiento | Voz y audio | 32% | 2,6 |
| Medios y entretenimiento | Generación de contenido | 14% | 2,3 |
| Cripto y web3 | Agentes y automatización | 37% | 2,0 |
| Comercio y retail | Asistente / chatbot | 38% | 1,8 |
| Turismo y viajes | Asistente / chatbot | 39% | 1,8 |
| Educación | Voz y audio | 23% | 1,8 |
| Educación | Generación de contenido | 10% | 1,6 |
| Ciencia e investigación | Documentos y búsqueda (RAG) | 37% | 1,5 |
| Agro y alimentos | Visión | 7% | 3,4 |

**Patrón:**

- **Industrias de datos físicos o de medición** (energía, agro, industria): predicción y visión.
- **Industrias de contenido** (marketing, medios, educación): generación de contenido y voz.
- **Industrias de atención al cliente** (comercio, turismo): asistentes.
- **Industrias de conocimiento** (ciencia, legal, gobierno): documentos y búsqueda.

### 3. ¿Coincide con el uso en empresas?

Se cruzaron 11 industrias que tienen equivalente en un sector NACE de Eurostat. La
correlación entre la proporción de repos con IA en GitHub y el % de empresas que usan IA
en 2025 es **ρ = 0,45 (p ≈ 0,09)**. No es significativa, pero es el doble de la que tenía
la señal de investigación científica (0,22). Las mayores diferencias están en medios y
marketing: alto uso empresarial (56% y 48%) con intensidad moderada en GitHub. Esto es
coherente con que esas empresas *compran* herramientas de IA más que *construirlas*.

### 4. Prueba por país (Innovation Graph → Eurostat): no evaluable

El Innovation Graph solo publica topics con 100 o más desarrolladores por país y trimestre.
Con ese corte, solo 7 países europeos tienen datos suficientes, y eso no alcanza para
medir anticipación. Se observa un patrón descriptivo: la proporción de topics de IA en
Europa se mantuvo estable entre 2020 y 2023 y saltó en 2025–2026 (por ejemplo, Alemania
pasó de 4% a 10% y España de 3% a 16%), al mismo tiempo que la adopción empresarial.

## Proyección de aplicación (a marzo de 2027)

**Backtest:** se ajustó con mayo–octubre de 2025 y se predijo noviembre de 2025–marzo de 2026.

| Modelo | Participación de cada industria: error mediano | Tasa de IA por industria: error mediano |
|---|---|---|
| **Persistencia** | **10%** | **27%** |
| Tendencia log-lineal | 26% | 58% |
| Tendencia amortiguada | 18% | 41% |

**La composición por industria y la tasa de IA en el producto fueron estables durante los
11 meses.** Extrapolar tendencias empeora la predicción e incluso apunta en la dirección
equivocada (correlación del cambio: −0,29 en participación). Por lo tanto, **la mejor
proyección validada a marzo de 2027 es que el mapa actual se mantenga**, con estos rangos
del 80% (`outputs/github_resultados.json`):

| Industria | Tasa de IA en el producto (mar-2026) | Rango 80% a mar-2027 |
|---|---|---|
| Energía y clima | 25% | 10 – 55% |
| Ciencia e investigación | 18% | 7 – 39% |
| Empleo y RR. HH. | 17% | 7 – 38% |
| Finanzas y seguros | 13% | 5 – 29% |
| Salud | 10% | 4 – 21% |
| Educación | 10% | 4 – 22% |
| Comercio y retail | 5% | 2 – 11% |
| Videojuegos | 4% | 2 – 8% |

**Lectura:** en estos datos, la IA dentro del producto no se está "extendiendo" a nuevas
industrias mes a mes. Crece en volumen junto con todo lo demás, porque los agentes
multiplican la actividad, pero el mapa de *dónde* y *para qué* ya está definido. La
pregunta de qué industrias van a acelerar no se puede responder con 11 meses de datos
dominados por el lanzamiento de cada agente.

## Limitaciones

- **Solo repos públicos que usan agentes de código.** Es un subconjunto sesgado hacia desarrolladores tempranos, proyectos personales y startups.
- **Cobertura del 2,4%** y precisión de ~84% en la clasificación.
- **La IA en el producto se infiere de los títulos de PR.** Mirar dependencias (`openai`, `transformers`, `langchain`) sería más preciso.
- **11 meses de serie**, con cambios fuertes en la mezcla de agentes: el agente dominante en 2025 no es el mismo que en 2026.

## Reproducir

```bash
python -m tjepa.github_cruces      # clasificación (≈6 min; requiere prs_light.parquet de AIDev)
python -m tjepa.github_analisis    # cruces, backtest y proyección
python tjepa/plot_github.py        # gráfico
```
