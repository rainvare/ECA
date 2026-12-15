# Librería `eca`: proyectá la IA en tu organización

ECA tiene tres capas para tres públicos. La **web** cuenta los hallazgos. La **librería**
(esta página) es el motor para analistas y equipos de datos. El **servidor MCP** lleva la
evidencia a quien decide, a través del asistente de IA que ya usa.

`eca` lleva la evidencia de este proyecto a una organización concreta. Sirve para:

1. **Proyectar la adopción de IA** de la organización (equipos, procesos o empleados que la usan) con el mismo método validado del proyecto: curva S, elección del método por backtest sobre la propia serie y rangos del 80% a partir de errores observados.
2. **Compararse con referencias externas**: investigación científica por disciplina (OpenAlex, proyección 2030), empresas por país y sector (Eurostat 2021–2025) y lo que se construye en GitHub.
3. **Encontrar implementaciones posibles** del catálogo (maduras, oportunidades, tempranas) con su evidencia.
4. **Clasificar textos propios** (proyectos, procesos, tickets) por industria y tipo de aplicación de IA, con palabras clave o con **la API de IA de la organización**.
5. **Conectarse como servidor MCP**, para que el asistente de IA de la organización use estas herramientas junto con sus datos internos.

El núcleo es **no generativo**: proyecciones y clasificación por palabras clave funcionan sin
ninguna API. La API de IA es opcional y solo se usa si se configura y se pide explícitamente.

## Instalación

```bash
pip install "eca[mcp] @ git+https://github.com/rainvare/ECA.git"
# o, desde una copia del repo:
pip install -e ".[mcp]"
```

## Uso rápido (Python)

```python
import pandas as pd
import eca

# 1. Proyectar: % de equipos que usan IA, mes a mes
df = pd.read_csv("ejemplos/adopcion_organizacion.csv", parse_dates=["mes"])
serie = df.set_index("mes")["pct_equipos_con_ia"]
p = eca.proyectar(serie, horizonte=12, frecuencia="M",
                  pendiente_ref=eca.pendiente_sector("M73-M75", periodos_por_anio=12))
print(p.metodo, p.backtest)        # método elegido y error de cada método en el backtest
print(p.tabla)                     # p, p10, p90 por mes (proporciones)

# 2. Referencias de la industria
b = eca.benchmark("Legal", pais="ES")

# 3. Oportunidades a partir de una descripción libre
eca.oportunidades("Estudio contable de 40 personas; conciliación bancaria y auditoría", top=3)

# 4. Compararse con el sector
eca.posicionar(30, industria="Marketing y ventas")

# 5. Diagnóstico ejecutivo (determinístico, sin modelo de lenguaje)
d = eca.diagnostico("estudio jurídico", pct_adopcion=15, procesos="contratos y expedientes", pais="ES")
print(d.a_markdown())   # síntesis, espacios vacíos, nivel de evidencia y preguntas para el equipo
d.a_dict()              # lo mismo, estructurado
```

## Evidencia trazable y suavizado

Cada bloque informa su fuente, su tamaño de muestra y un nivel de evidencia: **alta** (≥200
casos), **media** (≥50), **baja** (≥15) o **señal débil** (<15: tomarlo como hipótesis).

```python
eca.nivel_evidencia(8, "AIDev", "repos con IA")   # {'nivel': 'señal débil', 'texto': ...}
eca.cruces("aplicaciones", prior=20)              # industria × tipo de IA, suavizado
eca.cruces("librerias", prior=0, industria="Legal")   # sin suavizar
eca.benchmark("Legal", prior=50)                  # suavizado más fuerte
```

`prior` es la cantidad de repositorios ficticios con la tasa global que se suman a cada industria
(bayes empírico): con pocos datos, la industria se acerca al promedio en lugar de exagerar. Todas
las funciones devuelven `DataFrame` o `dict` serializables a JSON.

## Fuera de Europa: benchmarks propios

Eurostat describe empresas europeas. Hay dos formas de usar ECA en otros países:

1. **Madurez relativa:** `eca.madurez_relativa(["M69-M71"])` dice cuántas veces más IA usa el
   sector que el promedio de las empresas. Esa posición entre sectores viaja mejor entre países que
   el nivel absoluto.
2. **Benchmark propio:** una encuesta local o de una cámara sectorial.

```python
ref = eca.cargar_benchmark("encuesta_camara.csv")   # columnas anio, pct
eca.diagnostico("retail", pct_adopcion=12, referencia=ref)
eca.posicionar(12, "retail", referencia=ref)
eca.proyectar(serie, pendiente_ref=eca.pendiente_referencia(ref, periodos_por_anio=12))
```

### Series cortas

Con menos de 6 puntos no hay backtest posible. `proyectar` usa la pendiente del sector de
Eurostat si se pasa `pendiente_ref` (ver `pendiente_sector`) y lo advierte en `p.advertencias`.

## Conectar la API de IA de la organización

Cualquier endpoint **compatible con OpenAI** sirve: proveedores en la nube, Azure, OpenRouter,
LiteLLM o modelos locales (Ollama, vLLM, LM Studio).

```bash
export ECA_LLM_BASE_URL="http://localhost:11434/v1"   # p. ej. Ollama local
export ECA_LLM_API_KEY=""                              # clave si el proveedor la requiere
export ECA_LLM_MODEL="llama3.1"
export ECA_EMBED_MODEL="nomic-embed-text"              # opcional, para ordenar oportunidades
```

```python
from eca import ClienteIA, clasificar, oportunidades
c = ClienteIA()                                  # toma la configuración del entorno
clasificar(["Revisión de contratos de proveedores con búsqueda en documentos"], cliente=c)
oportunidades("Hospital de 200 camas con guardia y diagnóstico por imagen", cliente=c)
```

La clasificación con API devuelve también la clasificación por palabras clave y si coinciden.
Así se puede auditar el modelo. **Ningún dato sale de la máquina** si no se crea un `ClienteIA`.

El cálculo estadístico (proyecciones, benchmarks, suavizado, diagnóstico) nunca usa el modelo de
lenguaje. El cliente lleva la cuenta de costo y latencia:

```python
c.uso   # {'llamadas': 12, 'tokens_entrada': 3400, 'tokens_salida': 610, 'segundos': 8.2}
```

## Servidor MCP

Cada herramienta devuelve una `sintesis` en lenguaje natural, la `evidencia` (fuente, tamaño
de muestra y nivel) y los `datos` estructurados. El servidor le indica al asistente que transmita
el nivel de evidencia y que presente las señales débiles como hipótesis.

```bash
eca mcp                                   # local (stdio), para el asistente de una persona
eca mcp --http --host 0.0.0.0 --port 8000 # remoto: http://servidor:8000/mcp
docker build -t eca . && docker run -p 8000:8000 eca
```

El modo remoto es para que el equipo de TI lo conecte una vez al asistente corporativo y la
dirección lo use sin instalar nada. Si se expone fuera de la red interna, conviene ponerlo detrás
de un proxy con autenticación.

Preguntas que la dirección puede hacerle a su asistente con ECA conectado:

- "¿En qué están usando IA las empresas de mi sector y qué oportunidades estamos ignorando?"
- "Somos un estudio jurídico con 15% de los equipos usando IA. ¿Cómo estamos frente al sector?"
- "Con estos datos mensuales de uso, ¿dónde vamos a estar en un año?"
- "¿Qué tan confiable es ese dato?"

Configuración típica de un cliente MCP:

```json
{"mcpServers": {"eca": {"command": "eca", "args": ["mcp"],
  "env": {"ECA_LLM_BASE_URL": "...", "ECA_LLM_MODEL": "..."}}}}
```

| Herramienta | Qué hace |
|---|---|
| `eca_diagnostico` | Síntesis ejecutiva: sector, posición, espacios vacíos, evidencia y preguntas para el equipo |
| `eca_proyectar_adopcion` | Proyecta una serie de adopción con backtest y rango del 80% |
| `eca_benchmark_industria` | Investigación, empresas por país y GitHub para una industria |
| `eca_oportunidades` | Implementaciones posibles ordenadas por similitud con la organización |
| `eca_clasificar_textos` | Clasifica textos por industria y aplicación (palabras clave o API de IA) |
| `eca_posicionar_organizacion` | Compara el % de adopción con el sector |
| `eca_industrias`, `eca_metodologia` | Industrias disponibles y límites de la evidencia |

Con otros servidores MCP de la organización conectados (planillas, tickets, repositorios), el
asistente puede, por ejemplo, contar cuántos equipos usan IA por mes, pasar esa serie a
`eca_proyectar_adopcion`, clasificar los proyectos internos y cruzarlos con `eca_oportunidades`.

## Línea de comandos

```bash
eca proyectar ejemplos/adopcion_organizacion.csv --periodo mes --valor pct_equipos_con_ia \
    --horizonte 12 --frecuencia M --industria "Marketing y ventas"
eca clasificar ejemplos/procesos.txt [--api]
eca oportunidades --descripcion "..." [--industria Salud] [--api]
eca benchmark Legal --pais ES
eca posicionar 30 --industria "Marketing y ventas"
eca diagnostico "estudio jurídico" --adopcion 15 --procesos "contratos y expedientes" [--referencia local.csv] [--json]
eca industrias
eca mcp [--http --port 8000]
```

## Qué está validado y qué no

- **Validado:** el método de proyección. En el proyecto, la curva S tuvo un error relativo mediano del 27% a 5 años en 2020→2025. En tu organización, el método se elige y se mide sobre tu propia serie.
- **Validado:** la clasificación por palabras clave (~84% de precisión en industria sobre repos de GitHub). En textos en español de organizaciones no está medida: conviene revisar una muestra o comparar con la API de IA.
- **No validado:** que la investigación o GitHub anticipen la adopción de una organización (ver `RESULTADOS_USO_EMPRESAS.md` y `RESULTADOS_GITHUB.md`). Las referencias sirven para **comparar**, no para predecir.
- **Las "oportunidades" son hipótesis con evidencia**, no recomendaciones de inversión.

## Datos incluidos (`eca/benchmarks/`)

Fuentes: OpenAlex (CC0), Eurostat `isoc_eb_ain2`, AIDev v5 (CC-BY-4.0) y GitHub Innovation Graph (CC0).
Se regeneran con `python -m tjepa.exportar_benchmarks` a partir de los resultados del proyecto.
