# Prueba: ¿la IA en la investigación anticipa el uso de IA en las empresas?

> **Estado:** prueba con resultado negativo. Queda en la rama `uso-empresas` como registro;
> no se integra a `main`.

## Pregunta

Si la penetración de la IA en la investigación de un sector (medida con OpenAlex) creció
antes, ¿sus empresas la adoptan más o más rápido? Si fuera así, la proyección de
investigación a 2030 (`REPORTE_IA_2030.md`) serviría para proyectar el uso empresarial.

## Datos

- **Uso en empresas:** Eurostat `isoc_eb_ain2`. Es el porcentaje de empresas con 10 o más empleados que usan al menos una tecnología de IA, por país y sector NACE, en 2021, 2023, 2024 y 2025. Archivo: `data/eurostat/isoc_eb_ain2_E_AI_TANY.json`.
- **Investigación:** penetración de IA por subcampo de OpenAlex entre 1995 y 2025 (mismos datos que `main`).
- **Puente entre ambos:** una correspondencia manual entre 29 sectores NACE y entre 1 y 4 subcampos de OpenAlex cada uno (`CROSSWALK` en `tjepa/uso_empresas.py`).

## Prueba 1: anticipación (UE27, 28 sectores)

Se mide la correlación de Spearman entre la IA en la investigación del sector en un año
dado y el uso empresarial en 2025. La significancia se calcula con un test de permutación:
1.000 asignaciones al azar de subcampos a sectores.

| Investigación en | ρ con el uso en 2025 | p | ρ con el crecimiento 2021→2025 | p |
|---|---|---|---|---|
| 2024 | +0.22 | 0.19 | +0.19 | 0.13 |
| 2020 | +0.12 | 0.34 | +0.06 | 0.30 |
| 2015 | +0.07 | 0.44 | +0.02 | 0.36 |
| 2010 | +0.04 | 0.53 | −0.02 | 0.46 |

**No hay anticipación detectable.** La correlación es débil, no significativa y **se
debilita cuanto más atrás se mira**, que es lo contrario de lo que esperaríamos si la
investigación anticipara la adopción.

## Prueba 2: predicción fuera de muestra (panel de 639 combinaciones país × sector)

Se predice el uso en 2025 con información hasta 2023 y hasta 2024. Se compara un modelo de
panel (nivel propio, tendencia, nivel del país y nivel del sector en la UE) con y sin la
señal de investigación. Los valores son el error absoluto medio en puntos porcentuales:

| | 2023→2025 | 2024→2025 |
|---|---|---|
| Persistencia | 13.9 | 8.1 |
| Tendencia propia (curva S) | 15.2 | 7.6 |
| Panel sin investigación | 13.5 | **5.7** |
| Panel + investigación (rezago 0 / 3 / 5 / 8 años) | 13.5 / 13.2 / 12.6 / 13.4 | 5.8 / 5.8 / 6.0 / 6.8 |

**La señal de investigación no mejora la predicción de forma consistente.** Mejora con un
rezago a 2 años y empeora en los demás casos. Con tantas combinaciones probadas, esa mejora
aislada es compatible con el azar.

## Por qué no funcionó (hipótesis)

1. **La adopción empresarial reciente es transversal, no disciplinar.** Los sectores que más usan IA en 2025 son programación (66%), edición y medios (56%), I+D (52%), publicidad e investigación de mercado (48%) y consultoría legal y contable (38%). Son sectores de trabajo intelectual que adoptan IA generativa de texto. La IA en la investigación de "su" disciplina no captura eso.
2. **Hubo un cambio de régimen después de 2023.** El uso en la UE pasó de 8% (2023) a 20% (2025). Todos los modelos entrenados con 2021→2023 subestiman el salto, igual que pasó con la proyección de investigación.
3. **La correspondencia sector ↔ disciplina es manual y gruesa.** Con 4 años y 28 sectores, el poder estadístico es bajo.

## Lo que sí deja

- **Para predecir el uso empresarial a corto plazo** sirve un modelo de panel: nivel propio + nivel del país + nivel del sector en la UE. Reduce el error a 1 año de 8.1 a 5.7 puntos, frente a suponer que nada cambia.
- **Para conectar investigación y uso, el puente probablemente no son los sectores sino las tareas u ocupaciones.** Habría que usar datos de exposición o uso por tarea, como avisos de empleo con habilidades de IA o el suplemento de IA del Census (BTOS) por función de negocio, en vez de la disciplina "de origen" de cada sector.

## Reproducir

```bash
python -m tjepa.uso_empresas --perm 1000   # ≈15 s
```
