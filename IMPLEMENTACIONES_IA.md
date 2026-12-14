# Implementaciones posibles de IA por industria (con evidencia)

> **Rama `uso-empresas`.** Traduce los análisis anteriores a implementaciones concretas.

## Cómo se armó

Para cada industria se cruzan tres fuentes de evidencia:

1. **Oferta (qué se construye):** funciones concretas extraídas de los títulos de PR de los 3.418 repos que construyen IA en el producto (por títulos o por librerías). Se tomaron las frases más distintivas de cada industria frente al resto (log-odds). El número indica cuántos repos distintos la mencionan.
2. **Investigación:** penetración de IA en la disciplina académica equivalente en 2025 y su proyección a 2030 (`REPORTE_IA_2030.md`, en `main`).
3. **Empresas:** % de empresas de la UE del sector que usaban IA en 2025 (Eurostat).

Con eso cada implementación queda en una de tres etapas:

- **Madura:** mucha oferta, demanda clara. Se puede implementar hoy con componentes conocidos.
- **Oportunidad:** la investigación o las empresas crecen, pero hay poca oferta en código abierto. Es el **hueco** a ocupar.
- **Temprana:** poca evidencia en las tres fuentes. Es una apuesta.

## Catálogo

### Etapa: madura

| Industria | Implementación concreta | Qué se construye hoy (repos) | Investigación 2025 → 2030 | Empresas UE 2025 |
|---|---|---|---|---|
| Educación | **Tutor con IA** que genera lecciones, quizzes y flashcards con repetición espaciada; panel docente | ai tutor (28), quiz generation (20), flashcard generation (13), lesson generation (11), teacher dashboard (16) | Educación 2,7% → **16,4%** (×6) | – |
| Empleo y RR. HH. | **Análisis de CV y matching** candidato–oferta; adaptación de CV y carta de presentación | job search (19), cover letter (14), ai resume (13), resume tailoring (9), job matching (8) | RR. HH. 3,9% → **14,3%** (×3,7) | Servicios administrativos 19% |
| Salud | **Notas clínicas y admisión de pacientes**: resumen del paciente, historial, análisis de síntomas, salud mental | clinical notes (7), patient intake (5), patient summary (4), symptom analysis (4), mental health (7) | Informática médica 40% → 45%; Psiquiatría 1,3% → 4,0% | – |
| Finanzas | **Lectura de extractos bancarios y flujo de caja**; gestión de riesgo y portafolio | bank statement (14), cash flow (15), risk management (39), portfolio optimization (13) | Economía y finanzas 1,8% → **13,9%** (×7,8); Contabilidad 1,8% → 5,3% | – |
| Marketing | **Puntuación de leads** y generación de contenido SEO | lead generation (11), seo optimization (11), lead scoring (7), ai content (9) | Marketing 4,5% → 8,9% | Publicidad **48%** |
| Medios | **Recomendación** y generación de música, podcast y video | movie recommendation (6), ai music (5), podcast generation (4), video creation (4) | Comunicación 4,2% → 9,3% | Edición y medios **56%** |
| Alimentos | **Planificación de comidas** y generación o extracción de recetas | shopping list (27), meal plan (21), recipe generation (18), recipe extraction (9) | Ciencia de alimentos ~0,1% | Industria alimentaria 12% |

### Etapa: oportunidad (demanda que crece, poca oferta)

| Industria | Implementación concreta | Por qué es un hueco |
|---|---|---|
| **Legal** | **Análisis de contratos y búsqueda de jurisprudencia** con RAG sobre documentos propios; control de cumplimiento normativo | Derecho 5,4% → **15%** en investigación y 38% de las consultoras legales y contables de la UE usan IA, pero **solo 14 repos** de IA legal. Los pocos que hay usan APIs de LLM (83%) |
| **Contabilidad** | **Conciliación bancaria y clasificación automática de gastos**; detección de anomalías para auditoría | Economía y finanzas ×7,8 y contabilidad ×3 en investigación; en GitHub domina el trading (54 bots) y hay pocos repos de contabilidad operativa |
| **Sector público** | **Gestión de expedientes y atención ciudadana**: ingestión y clasificación de documentos, respuesta a consultas | Administración pública 1,0% → 4,4% (×4,3). El H-JEPA proyecta la convergencia IA ↔ administración pública hacia 2029. **Solo 29 repos**, y el más frecuente es un pipeline de ingestión |
| **Odontología, veterinaria y radiología** | **Apoyo diagnóstico por imagen** en clínicas chicas (radiografías dentales y veterinarias) | Radiología 10,6% → **21,8%**, odontología ×3,7 y pequeños animales ×4,4 en investigación. Los repos de salud construyen administración (pacientes, notas), **casi no imagen** |
| **Logística** | **Pronóstico de demanda y optimización de rutas e inventario** | Investigación operativa 13% → **21%**; transporte 4% → 6%. Solo 27 repos de logística con IA y apenas 3% usa APIs de LLM: el espacio de ML predictivo está libre |
| **Bibliotecas y archivos** | **Catalogación y búsqueda semántica** en archivos y fondos documentales | Es la convergencia de IA mejor ubicada en el pronóstico del H-JEPA a 2029; Library & Information Sciences 2,5% → 7,4% |
| **Industria** | **Mantenimiento predictivo, gemelo digital e inspección visual de calidad** | 88 repos (predictive maintenance 8, digital twin 7, object detection 5) y 43% usa visión. Las empresas de maquinaria y electrónica de la UE ya están en 26–37% |

### Etapa: temprana (poca evidencia)

| Industria | Implementación | Evidencia |
|---|---|---|
| Construcción e ingeniería civil | Inspección por visión y estimación de costos | El H-JEPA proyecta la convergencia IA ↔ ingeniería civil, pero la investigación crece poco (1,8% → 2,3%), hay 8 repos y 11% de empresas |
| Energía | Pronóstico de generación solar y automatización energética del hogar | solar forecast (7) y home assistant (7); la investigación en energía con IA casi no crece (0,8% → 1,2%) |
| Agro (cultivos) | Recomendación de cultivos | crop recommendation (6); la agronomía con IA es ~0,1% |
| Turismo | Planificador de viajes con agentes | trip planner (6); turismo 0,8% → 2,5%; 21% de los hoteles de la UE |

## Lectura

- **Las implementaciones maduras son casi todas de lenguaje** (tutores, CV, notas clínicas, contenido). Las de **oportunidad** combinan dos cosas: **documentos propios del sector** (legal, contabilidad, sector público, archivos) o **predicción y visión con datos del sector** (imagen clínica, logística, industria).
- **Los huecos más claros** están donde la investigación y las empresas ya se mueven pero el código abierto todavía no: **legal, contabilidad, sector público e imagen clínica en clínicas chicas**.
- **El volumen de oferta no mide valor.** Los bots de trading dominan el código de finanzas (54 repos), pero no hay evidencia de que sea donde las empresas adoptan IA.

## Limitaciones

- **Las frases salen de títulos de PR** y son indicios de qué se construye, no un inventario completo.
- **Industrias con pocos repos** (legal, sector público, construcción): la evidencia de oferta es escasa justamente porque son huecos.
- **La proyección de investigación es bibliométrica** (ver `REPORTE_IA_2030.md`), y la relación investigación → empresas no se pudo validar (`RESULTADOS_USO_EMPRESAS.md`). Las "oportunidades" son hipótesis con evidencia, no predicciones validadas.
