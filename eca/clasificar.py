"""Clasificación de textos por industria, IA en el producto y tipo de aplicación.

Dos modos:
  - palabras clave (por defecto, no generativo y reproducible): las mismas reglas validadas en
    el análisis de GitHub del proyecto (precisión ~84% en industria).
  - con la API de IA de la organización (`ClienteIA`): un modelo de lenguaje elige entre las mismas
    etiquetas. Útil para textos largos o en otros idiomas. Se puede comparar con las palabras clave.
"""
from __future__ import annotations

import json
import re

INDUSTRIAS = {'Salud': '\\b(patient|clinic(al)?|hospital|medical|medicine|doctor|nurs(e|ing)|ehr|emr|fhir|hl7|dental|dentist|pharma(cy|ceutical)?|radiolog\\w*|telemedicine|telehealth|mental[- '
          ']health|therapy|therapist|healthcare|health[- '
          ']?care|vitals|symptom\\w*|prescription|paciente|salud|médic\\w*|clínic\\w*)\\b',
 'Finanzas y seguros': '\\b(bank(ing)?|fintech|loan|lending|credit[- '
                       ']score|invoice\\w*|accounting|bookkeeping|ledger|tax(es)?|payroll|insurance|insurer|underwriting|portfolio[- '
                       ']?(optimi\\w*|risk|manag\\w*)|stock(s)?[- ]?(price|market|screener)|trading[- '
                       ']?(bot|strategy|engine)|backtest\\w*|financ(e|ial)|budget(ing)?|expense[- '
                       ']tracker|mortgage|wealth|broker(age)?|forex|finanz\\w*|contab\\w*|factura\\w*)\\b',
 'Cripto y web3': '\\b(crypto(currenc(y|ies)|s)?|blockchain|web3|defi|ethereum|solana|bitcoin|nft\\w*|smart[- '
                  ']contract\\w*|token(omics)?[- '
                  ']?(swap|launch|sale)|dex|evm|solidity|airdrop|staking|onchain|on-chain)\\b',
 'Educación': '\\b(student\\w*|teacher\\w*|school\\w*|classroom|online[- '
              ']course\\w*|lesson\\w*|quiz\\w*|curriculum|tutor(ing)?|e-?learning|lms|edtech|homework|exams?|examination\\w*|flashcard\\w*|learning[- '
              ']platform|educa\\w*|alumno\\w*|escuela|curso\\w*)\\b',
 'Comercio y retail': '\\b(e-?commerce|ecommerce|shop(ify|ping)?[- '
                      ']?(cart|store)?|storefront|checkout|product[- ]catalog|retail|point[- ]of[- '
                      ']sale|pos[- ]system|marketplace|order[- ]management|tienda|carrito)\\b',
 'Legal': '\\b(legal|lawyer\\w*|law[- ]firm|attorney|contract[- '
          '](review|analysis|management)|litigation|jurisprud\\w*|statute\\w*|paralegal|abogad\\w*|jurídic\\w*)\\b',
 'Inmobiliario y construcción': '\\b(real[- ]estate|propert(y|ies)[- ]?(listing|management)|rental[- '
                                ']property|landlord|realtor|construction|bim|architect(ure)?[- '
                                ']?(firm|design)|building[- ]permit|inmobiliari\\w*)\\b',
 'Logística y transporte': '\\b(logistic\\w*|shipping|shipment\\w*|fleet|freight|warehouse\\w*|supply[- '
                           ']chain|last[- ]mile|route[- ]optimi\\w*|trucking|rail(road)?[- '
                           ']?(network|operations)|aviation|airline|flight[- '
                           ']?(tracker|booking|operations)|delivery[- ]?(app|tracking|driver))\\b',
 'Energía y clima': '\\b(energy|solar|photovoltaic|wind[- ]?(farm|turbine)|battery[- '
                    ']?(storage|management)|power[- ]grid|smart[- ]grid|ev[- ]charg\\w*|carbon[- '
                    ']?(emission\\w*|footprint|credit\\w*)|ghg|greenhouse[- ]gas|climate|utility[- '
                    ']billing|electricity|oil[- ]and[- ]gas)\\b',
 'Agro y alimentos': '\\b(agri\\w*|farm(ing|er|s)?|crop\\w*|livestock|harvest\\w*|irrigation|soil|greenhouse|restaurant\\w*|recipe\\w*|food[- '
                     ']?(delivery|ordering|safety)?|menu[- ]planner|meal\\w*|cocina|receta\\w*|agro\\w*)\\b',
 'Industria y manufactura': '\\b(manufactur\\w*|factory|factories|plc|cnc|scada|industrial|iot|predictive[- '
                            ']maintenance|production[- ]line|quality[- ]control|digital[- '
                            ']twin|robot(ic)?s?|ros2?|drone\\w*|automotive|vehicle[- '
                            ']?(telemetry|diagnostics))\\b',
 'Videojuegos': '\\b(game(play|dev)?|gaming|unity3?d?|godot|unreal|npc\\w*|level[- '
                ']editor|sprite\\w*|roguelike|rpg|mmo\\w*|minecraft|roblox|multiplayer|leaderboard)\\b',
 'Medios y entretenimiento': '\\b(music|song\\w*|spotify|video[- ]?(editor|streaming[- '
                             ']platform)|movie\\w*|film\\w*|podcast\\w*|twitch|anime|manga|comic\\w*|novel\\w*|story[- '
                             ']?(generator|writing)|news[- ]?(aggregator|feed|site))\\b',
 'Marketing y ventas': '\\b(marketing|seo|ad[- ]?(campaign|copy)|advertis\\w*|crm|lead[- '
                       ']?(gen\\w*|scoring)|newsletter|email[- ]campaign|social[- ]media[- '
                       ']?(post|manager|scheduler)|influencer\\w*|sales[- '
                       ']?(pipeline|funnel|outreach)|copywriting)\\b',
 'Empleo y RR. HH.': '\\b(recruit\\w*|hiring|job[- '
                     ']?(board|portal|search|application|posting)s?|resume\\w*|cv[- '
                     ']?(builder|parser)|candidate\\w*|applicant\\w*|hr[- ]?(system|portal)|human[- '
                     ']resources|onboarding[- ]employees|empleo|curriculum[- ]vitae)\\b',
 'Gobierno y sector público': '\\b(government|gov(tech)?|citizen\\w*|municipal\\w*|public[- '
                              ']sector|election\\w*|voting|census|civic|parliament|legislat\\w*|gobierno|municipalidad|ciudadan\\w*)\\b',
 'Turismo y viajes': '\\b(travel\\w*|hotel\\w*|booking[- '
                     ']?(system|engine)|itinerar\\w*|tourism|tourist\\w*|vacation|trip[- '
                     ']?planner|hostel|airbnb|viaje\\w*|turismo)\\b',
 'Deporte y bienestar': '\\b(fitness|workout\\w*|gym|sport\\w*|football|soccer|basketball|tennis|running[- '
                        ']tracker|yoga|meditation|habit[- ]tracker|nutrition\\w*|calorie\\w*|wellness)\\b',
 'Ciencia e investigación': '\\b(bioinformatic\\w*|genom\\w*|protein\\w*|molecul\\w*|chemistr\\w*|physics|astronom\\w*|neuroscien\\w*|climate[- '
                            ']model\\w*|research[- ]?(paper|tool|pipeline)|lab[- '
                            ']?(notebook|automation)|microscop\\w*|single[- ]cell|dna|rna|sequencing)\\b'}

IA_PRODUCTO = '\\b(llms?|gpt-?\\d*\\w*|openai[- ]?(api|client|integration)?|chat[- ]?bot\\w*|chat[- ]?gpt|rag|retrieval[- ]augmented|embedding\\w*|vector[- ]?(db|store|search|database)|langchain|llamaindex|ollama|gemini[- ]?(api|integration)|llm[- ]?(api|provider)|inference|machine[- ]learning|ml[- ]?(model|pipeline)|deep[- ]learning|neural[- ]net\\w*|classifier|computer[- ]vision|object[- ]detection|yolo|ocr|speech[- ]to[- ]text|text[- ]to[- ]speech|tts|whisper|transcri\\w*|recommend(ation|er)[- ]?(engine|system)?|sentiment|forecast\\w*|predict\\w*|anomaly[- ]detection|ai[- ]?(assistant|agent|powered|feature|chat|model|generated|tutor|coach|insights|summar\\w*)|agentic|multi-?agent|prompt[- ]?(engineering|template)|fine[- ]?tun\\w*|summari[sz]\\w*|generative|image[- ]generation|stable[- ]diffusion|diffusion[- ]model)\\b'

APLICACIONES = {'Asistente / chatbot': '\\b(chat[- ]?bot\\w*|assistant|copilot[- ]?(for|feature)|conversational|chat[- '
                        ']?(ui|interface|with)|ai[- ]chat|ai[- ]tutor|ai[- ]coach)\\b',
 'Documentos y búsqueda (RAG/OCR)': '\\b(rag|retrieval|embedding\\w*|vector[- '
                                    ']?(db|store|search|database)|semantic[- ]search|ocr|document[- '
                                    ']?(parsing|extraction|qa|analysis|processing)|pdf[- '
                                    ']?(parsing|extraction|chat)|knowledge[- ]base|summari[sz]\\w*)\\b',
 'Agentes y automatización': '\\b(ai[- ]agent\\w*|agentic|multi-?agent|autonomous[- ]agent|tool[- '
                             ']calling|function[- ]calling|workflow[- ]automation|mcp[- '
                             ']server|orchestrat\\w*)\\b',
 'Visión': '\\b(computer[- ]vision|object[- ]detection|image[- '
           ']?(classification|recognition|segmentation|analysis)|yolo|face[- '
           ']?(detection|recognition)|pose[- ]estimation|video[- ]analysis)\\b',
 'Voz y audio': '\\b(speech[- ]to[- ]text|text[- ]to[- ]speech|tts|stt|whisper|voice[- '
                ']?(assistant|agent|ai|clone|cloning)|transcri\\w*|audio[- ]?(analysis|generation))\\b',
 'Predicción y analítica': '\\b(forecast\\w*|predict\\w*|anomaly[- ]detection|recommend(ation|er)\\w*|risk[- '
                           ']scor\\w*|classifier|scoring[- ]model|churn|demand[- ]planning|time[- '
                           ']series)\\b',
 'Generación de contenido': '\\b(image[- ]generation|generate[- ]?(images?|content|posts?|copy)|text[- '
                            ']generation|stable[- ]diffusion|diffusion[- ]model|content[- ]generat\\w*|ai[- '
                            ']generated|copywriting|video[- ]generation|music[- ]generation)\\b'}

# Términos en español para textos de organizaciones (las reglas de arriba vienen de títulos de PR en inglés)
APLICACIONES_ES = {
    "Asistente / chatbot": r"\b(asistente\w*|chatbot\w*|agente conversacional|atención automática|responder consultas)\b",
    "Documentos y búsqueda (RAG/OCR)": r"\b(documentos?|búsqueda semántica|buscar en documentos|extracción de datos|lectura de facturas|revisión de contratos|resúmenes?|resumir|ocr|digitaliza\w*)\b",
    "Agentes y automatización": r"\b(agentes? de ia|automatiza\w*|flujo automático|orquesta\w*)\b",
    "Visión": r"\b(visión (artificial|por computadora)|reconocimiento de imágenes|inspección visual|detección de objetos|imágenes médicas|radiograf\w*)\b",
    "Voz y audio": r"\b(transcripci\w*|reconocimiento de voz|voz a texto|texto a voz|asistente de voz)\b",
    "Predicción y analítica": r"\b(pronóstic\w*|predic\w*|previsión|recomendaci\w*|detección de anomalías|clasificación automática|scoring|puntuaci\w*)\b",
    "Generación de contenido": r"\b(generación de contenido|generar (textos?|imágenes|contenido|publicaciones)|redacción automática)\b",
}
IA_PRODUCTO_ES = r"\b(inteligencia artificial|\bia\b|aprendizaje automático|modelos? de lenguaje|pronóstic\w*|predic\w*|clasificación automática|chatbot\w*|asistente virtual|visión artificial|transcripci\w*|detección de anomalías|recomendaci\w*|revisión de contratos|búsqueda semántica)\b"

INDUSTRIAS_ES = {
    "Finanzas y seguros": r"\b(contable|contabilidad|conciliación bancaria|facturas?|gastos|auditoría|tesorería|seguros?|créditos?|banco)\b",
    "Legal": r"\b(contratos?|legal(es)?|abogad\w*|jurídic\w*|jurisprudencia|cumplimiento normativo|litigios?)\b",
    "Logística y transporte": r"\b(depósito|flota|distribución|logístic\w*|rutas?|inventario|almacén|envíos?|transporte)\b",
    "Comercio y retail": r"\b(tienda( online)?|pedidos?|clientes|ventas minoristas|catálogo|comercio electrónico)\b",
    "Salud": r"\b(pacientes?|clínic\w*|hospital\w*|médic\w*|turnos médicos|historia clínica|odontolog\w*|veterinari\w*)\b",
    "Educación": r"\b(alumn\w*|estudiantes?|docentes?|escuelas?|cursos?|clases|universidad\w*)\b",
    "Empleo y RR. HH.": r"\b(recursos humanos|selección de personal|candidat\w*|búsquedas laborales|nómina|empleados)\b",
    "Gobierno y sector público": r"\b(expedientes?|trámites?|ciudadan\w*|municipi\w*|organismo público|administración pública)\b",
    "Industria y manufactura": r"\b(planta|fábrica|producción|mantenimiento predictivo|línea de producción|maquinaria|control de calidad)\b",
    "Marketing y ventas": r"\b(marketing|campañas?|leads?|prospectos?|publicidad|redes sociales|embudo de ventas)\b",
    "Energía y clima": r"\b(energía|solar|eléctric\w*|consumo energético|emisiones)\b",
    "Agro y alimentos": r"\b(cultivos?|campo|cosecha|ganad\w*|agro\w*|alimentos|restaurante\w*)\b",
    "Turismo y viajes": r"\b(turismo|hotel\w*|reservas|viajes?|hospitalidad)\b",
    "Inmobiliario y construcción": r"\b(inmobiliari\w*|propiedades|alquiler\w*|obras?|construcción)\b",
}
_IND = {k: re.compile(v + ("|" + INDUSTRIAS_ES[k] if k in INDUSTRIAS_ES else ""), re.I) for k, v in INDUSTRIAS.items()}
_APP = {k: re.compile(v + "|" + APLICACIONES_ES[k], re.I) for k, v in APLICACIONES.items()}
_IA = re.compile(IA_PRODUCTO + "|" + IA_PRODUCTO_ES, re.I)
SIN = "Sin industria identificada"


def _distintas(rx, texto):
    return {(m if isinstance(m, str) else m[0]).lower() for m in rx.findall(texto)}


def clasificar_texto(texto: str, min_palabras: int = 2) -> dict:
    """Clasifica un texto (descripción de proyecto, proceso, ticket, repo...) con palabras clave.

    La industria requiere al menos `min_palabras` palabras clave distintas (2 en el análisis validado;
    para descripciones cortas de una organización suele convenir 1)."""
    t = texto.lower()
    hits = {k: len(_distintas(rx, t)) for k, rx in _IND.items()}
    best = max(hits, key=hits.get)
    industria = best if hits[best] >= min_palabras else SIN
    ia = len(_IA.findall(t)) >= 1
    apps = [k for k, rx in _APP.items() if rx.search(t)]
    return {"industria": industria, "ia_en_producto": ia, "aplicaciones": apps,
            "evidencia": {k: sorted(_distintas(rx, t)) for k, rx in _IND.items() if hits[k]}}


def clasificar(textos: list[str], cliente=None, min_palabras: int = 1) -> list[dict]:
    """Clasifica una lista de textos. Si se pasa `cliente` (ClienteIA), usa el modelo de la organización
    y agrega la clasificación por palabras clave para comparar."""
    out = []
    for t in textos:
        kw = clasificar_texto(t, min_palabras)
        if cliente is None:
            out.append({"texto": t[:200], "metodo": "palabras_clave", **kw})
            continue
        try:
            llm = _clasificar_llm(t, cliente)
            out.append({"texto": t[:200], "metodo": "api_ia", **llm,
                        "palabras_clave": {k: kw[k] for k in ("industria", "ia_en_producto", "aplicaciones")},
                        "coincide_industria": llm["industria"] == kw["industria"]})
        except Exception as e:  # sin conexión o respuesta inválida: se usa la clasificación por palabras clave
            out.append({"texto": t[:200], "metodo": "palabras_clave", **kw, "error_api": str(e)[:200]})
    return out


def _clasificar_llm(texto: str, cliente) -> dict:
    etiquetas_ind = list(INDUSTRIAS) + [SIN]
    etiquetas_app = list(APLICACIONES)
    sistema = ("Clasificás descripciones de proyectos o procesos de una organización. Respondé solo con JSON "
               'con las claves "industria" (una de la lista), "ia_en_producto" (true si el proyecto incorpora '
               'funciones de IA para sus usuarios) y "aplicaciones" (subconjunto de la lista; vacío si no aplica).')
    usuario = (f"Industrias: {json.dumps(etiquetas_ind, ensure_ascii=False)}\n"
               f"Aplicaciones: {json.dumps(etiquetas_app, ensure_ascii=False)}\n\nTexto:\n{texto[:4000]}")
    r = cliente.chat_json([{"role": "system", "content": sistema}, {"role": "user", "content": usuario}])
    ind = r.get("industria", SIN)
    if ind not in etiquetas_ind:
        ind = SIN
    apps = [a for a in r.get("aplicaciones", []) if a in etiquetas_app]
    return {"industria": ind, "ia_en_producto": bool(r.get("ia_en_producto", False)), "aplicaciones": apps}
