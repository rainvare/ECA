# Validación experta de convergencias entre disciplinas

Gracias por participar. Vas a ver pares de disciplinas científicas (taxonomía de subcampos de
OpenAlex). Hoy esos pares **se citan o co-ocurren poco** entre sí. Un modelo estima que en los
próximos cinco años (hacia 2029) van a empezar a trabajar juntos con más frecuencia de lo que
se esperaría por azar.

Para cada par, completá la columna `puntaje` del archivo `pares_a_evaluar.csv`:

| Puntaje | Significado |
|---|---|
| 1 | Implausible: no veo razones para que converjan |
| 2 | Poco plausible |
| 3 | Plausible, pero no tengo señales concretas |
| 4 | Plausible: conozco señales (proyectos, financiamiento, publicaciones, problemas comunes) |
| 5 | Ya está ocurriendo o es muy probable |

Si no conocés lo suficiente alguna de las dos disciplinas, dejá el puntaje vacío y escribí `NS`
en `comentario`. En `comentario` podés anotar qué tema concreto los acercaría.

No sabés qué método propuso cada par, ni su puesto, a propósito: así la evaluación no se
contamina. Hay pares de varios métodos mezclados al azar.

Devolvé el archivo como `respuestas_<tu_nombre>.csv`, sin cambiar la columna `id`.
