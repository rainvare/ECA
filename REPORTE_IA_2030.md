# ¿Hasta dónde llega la IA en cinco años? Proyección 2030 con evidencia

**Pregunta:** ¿en qué disciplinas va a estar implementada la IA hacia 2030, y con qué evidencia lo sabemos?

**Respuesta corta:** la proporción de investigación científica que incorpora IA como tema central
pasaría de **2,7% (2025, promedio de las 248 disciplinas; 2,6% sobre todos los trabajos) a ~5% (2030)**, con un rango de 80% entre **3,1% y 11,9%**. El rango está
sesgado hacia arriba porque en los backtests la realidad tendió a superar las proyecciones.
El mayor salto relativo no ocurre en informática, donde la IA ya está madura, sino en
**ciencias sociales, educación, economía, gestión y odontología**.

![Penetración de la IA por campo](outputs/ia_penetracion_por_campo.png)

## 1. Qué se mide

- **Penetración de la IA en una disciplina X:** la proporción de trabajos de X que también tienen asignado el subcampo *Artificial Intelligence* de OpenAlex. Cada trabajo puede tener hasta 3 topics.
- **Datos:** 252 subcampos de OpenAlex, entre 1995 y 2025. Están en `data/openalex_subfields.npz` (co-ocurrencias) y `data/openalex_subfield_totals.npz` (totales por año).
- **Cómo leer el indicador:**
  - **Mide IA como tema central de la investigación**, no cualquier uso de una herramienta de ML. Es una **cota inferior** de la implementación real.
  - **Depende del clasificador de topics de OpenAlex**, que se aplica retroactivamente a todos los años con el mismo criterio.
  - **Mide adopción en investigación**, que suele anticipar la adopción industrial, pero no es lo mismo.

## 2. Cómo se proyecta y cómo se validó

Se compararon cinco modelos en una escala logit, donde una curva S de difusión es una recta:

| Modelo | Idea |
|---|---|
| Persistencia | Nada cambia |
| **Tendencia logit (curva S)** | Extrapola la curva de difusión de cada disciplina con sus últimos 5 años |
| Tendencia amortiguada | La misma pendiente, reducida a la mitad |
| GBM trayectoria | Aprende de todas las disciplinas a la vez, con rasgos de su historia |
| GBM + H-JEPA | Agrega rasgos del modelo de mundo latente (cuánto se acercan IA y X) |

**Evidencia:** se hicieron dos backtests. Cada modelo se entrenó solo con datos hasta el año de origen y se comparó su predicción a 5 años con lo que realmente pasó. Se evaluaron 248 subcampos con al menos 1.000 trabajos.

| Modelo | Error relativo mediano 2015→2020 | Error relativo mediano 2020→2025 | Orden del crecimiento (Spearman) 2015→2020 | Spearman 2020→2025 |
|---|---|---|---|---|
| Persistencia | 0,36 | 0,47 | – | – |
| **Tendencia logit (curva S)** | 0,40 | **0,27** | 0,08 | **0,33** |
| Tendencia amortiguada | 0,36 | 0,34 | 0,08 | 0,33 |
| GBM trayectoria | 0,41 | 0,51 | 0,28 | −0,15 |
| GBM + H-JEPA | 0,39 | 0,44 | **0,35** | 0,07 |

**Lectura:**

- **La curva S por disciplina es el modelo más confiable en promedio** y fue el mejor en el período más reciente: de 2020 a 2025 erró un 27% en la penetración final.
- **El H-JEPA aporta información real sobre *quién* crece más en épocas estables.** En 2015→2020 tuvo el mejor orden y 5 de 20 aciertos en el top de crecimiento. Además, siempre mejora al GBM sin él.
- **Ningún modelo aprendido anticipó la aceleración posterior a 2020**, que es un cambio de régimen. Aprendieron de un pasado más lento y subestimaron.
- **Por eso la proyección usa la curva S** y los intervalos salen de los errores observados en los backtests. Esos errores muestran un sesgo: la realidad superó a las proyecciones más seguido que al revés.

## 3. Resultados 2030

### Global (ponderado por volumen de cada subcampo)

| | 2020 | 2025 | 2030 (proyección) | Rango 80% |
|---|---|---|---|---|
| Trabajos con IA como tema | 1,7% | 2,7% | **5,0%** | 3,1% – 11,9% |

### Por campo

Ver el gráfico. Los campos que más se multiplican entre 2025 y 2030 son:

| Campo | 2025 | 2030 | Multiplicador |
|---|---|---|---|
| Odontología | 0,7% | 3,5% | ×4,8 |
| Veterinaria | 0,2% | 0,8% | ×4,0 |
| Ciencias sociales | 2,5% | 8,3% | ×3,4 |
| Inmunología y microbiología | 0,1% | 0,35% | ×3,2 |
| Economía, econometría y finanzas | 1,2% | 4,0% | ×3,3 |
| Negocios, gestión y contabilidad | 3,0% | 7,3% | ×2,4 |
| Farmacología | 1,5% | 3,5% | ×2,3 |
| Artes y humanidades | 1,4% | 3,3% | ×2,3 |
| Ciencia de materiales | 0,5% | 1,1% | ×2,3 |

Veterinaria e inmunología se multiplican rápido, pero desde niveles muy bajos: siguen por
debajo del 1% en 2030. En el otro extremo, química, ingeniería química, agronomía y ciencias
de la Tierra quedan por debajo del 1% y con poca aceleración: son los campos donde **la
evidencia no muestra todavía una curva de adopción en marcha**.

### Disciplinas con mayor aumento absoluto (al menos 20.000 trabajos por año)

| Subcampo | 2025 | 2030 | Rango 80% |
|---|---|---|---|
| Redes y comunicaciones | 21,9% | 37,1% | 25 – 65% |
| Historia y filosofía de la ciencia | 6,5% | 20,8% | 13 – 45% |
| Educación | 2,7% | 16,4% | 10 – 38% |
| Ciencias sociales generales | 18,9% | 32,5% | 22 – 60% |
| Economía, econometría y finanzas | 1,8% | 13,9% | 8,5 – 34% |
| Radiología y medicina nuclear | 10,6% | 21,8% | 14 – 47% |
| Comportamiento organizacional y RR. HH. | 3,9% | 14,3% | 9 – 35% |
| Derecho | 5,4% | 15,0% | 9 – 36% |
| Psicología aplicada | 3,2% | 11,2% | 7 – 28% |

El detalle de los 248 subcampos está en `outputs/ia_proyeccion_2030.csv`. Para cada uno incluye la penetración en 2015, 2020 y 2025, la proyección, el rango de 80% y el multiplicador.

## 4. Qué dice esto sobre el "alcance" de la IA

El patrón se parece al de la imprenta: primero transforma a quienes la producen y después a
quienes la usan. **La frontera de expansión de la IA hacia 2030 está en las disciplinas
humanas e institucionales** (educación, derecho, economía, gestión, administración pública,
salud clínica), no en la técnica. Ahí la penetración todavía es baja pero ya está en la parte
empinada de la curva S.

## 5. Limitaciones

- **El indicador es bibliométrico:** mide investigación, no implementación industrial ni económica. Una extensión natural es repetir el análisis con patentes o con ofertas de empleo.
- **El rango de 80% es ancho** (para el promedio global, de ×1,2 a ×4,4). La evidencia sostiene la **dirección y el orden** del crecimiento mejor que el número exacto.
- **Hay un cambio de régimen después de 2020** (modelos de lenguaje) que ningún modelo anticipó. Si ocurre otro, la proyección lo va a subestimar de nuevo.
- **El H-JEPA no se usa para el número final** porque en los backtests no superó a la curva S. Sí es útil para ordenar candidatos en períodos estables y para detectar convergencias (ver `outputs/forecast_2029.csv`).

## Reproducir

```bash
python -m tjepa.ai_projection        # backtests + proyección (≈10 min en CPU)
python tjepa/plot_ia.py              # gráfico
```

## Robustez de la medición

Contar solo la IA usada como **herramienta** (tema principal = la disciplina, IA como tema
secundario) da 2,4% en 2025 y 5,5% en 2030 (rango 3,5–12,3%). Contar la IA como **objeto** de
estudio da 2,2% y 3,9% (2,5–9,4%). El orden de las disciplinas en 2030 coincide en ρ = 0,94 con
la medida principal. Detalle en `outputs/robustez_resultados.json` y `outputs/robustez_definiciones.csv`.
