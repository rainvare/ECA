# Librería `eca`: proyectá la IA en tu organización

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

## Servidor MCP

```bash
eca mcp            # stdio
```

Configuración típica de un cliente MCP:

```json
{"mcpServers": {"eca": {"command": "eca", "args": ["mcp"],
  "env": {"ECA_LLM_BASE_URL": "...", "ECA_LLM_MODEL": "..."}}}}
```

| Herramienta | Qué hace |
|---|---|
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
eca industrias
```

## Qué está validado y qué no

- **Validado:** el método de proyección. En el proyecto, la curva S tuvo un error relativo mediano del 27% a 5 años en 2020→2025. En tu organización, el método se elige y se mide sobre tu propia serie.
- **Validado:** la clasificación por palabras clave (~84% de precisión en industria sobre repos de GitHub). En textos en español de organizaciones no está medida: conviene revisar una muestra o comparar con la API de IA.
- **No validado:** que la investigación o GitHub anticipen la adopción de una organización (ver `RESULTADOS_USO_EMPRESAS.md` y `RESULTADOS_GITHUB.md`). Las referencias sirven para **comparar**, no para predecir.
- **Las "oportunidades" son hipótesis con evidencia**, no recomendaciones de inversión.

## Datos incluidos (`eca/benchmarks/`)

Fuentes: OpenAlex (CC0), Eurostat `isoc_eb_ain2`, AIDev v5 (CC-BY-4.0) y GitHub Innovation Graph (CC0).
Se regeneran con `python -m tjepa.exportar_benchmarks` a partir de los resultados del proyecto.
