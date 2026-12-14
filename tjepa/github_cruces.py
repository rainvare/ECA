"""Cruces IA × industria en repositorios con PRs de agentes de código (AIDev v5).

Fuente: AIDev (hao-li/AIDev en Hugging Face, CC-BY-4.0): 7,7 M de PRs abiertos por
seis agentes de código comerciales en 961 mil
repositorios, hasta el 31/03/2026. Se usan solo título, fecha, repo, agente y estado.

Clasificación (no generativa, reproducible): por repositorio se concatena el nombre
del repo y hasta 80 títulos de PR, y se aplican expresiones regulares:
  - INDUSTRIAS: a qué dominio sirve el software.
  - IA_PRODUCTO: si el repo construye funciones de IA dentro del producto
    (LLM, RAG, visión, voz, predicción...), distinto de "usar un agente para programar".
  - APLICACIONES: tipo de aplicación de IA (asistente, documentos, agentes, ...).

Unidad de análisis: repositorio activo en un mes (al menos un PR de agente ese mes).
Como el volumen total depende del lanzamiento de cada agente, se analizan
proporciones dentro de cada mes, no conteos.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

INDUSTRIAS = {
    "Salud": r"\b(patient|clinic(al)?|hospital|medical|medicine|doctor|nurs(e|ing)|ehr|emr|fhir|hl7|dental|dentist|pharma(cy|ceutical)?|radiolog\w*|telemedicine|telehealth|mental[- ]health|therapy|therapist|healthcare|health[- ]?care|vitals|symptom\w*|prescription|paciente|salud|médic\w*|clínic\w*)\b",
    "Finanzas y seguros": r"\b(bank(ing)?|fintech|loan|lending|credit[- ]score|invoice\w*|accounting|bookkeeping|ledger|tax(es)?|payroll|insurance|insurer|underwriting|portfolio[- ]?(optimi\w*|risk|manag\w*)|stock(s)?[- ]?(price|market|screener)|trading[- ]?(bot|strategy|engine)|backtest\w*|financ(e|ial)|budget(ing)?|expense[- ]tracker|mortgage|wealth|broker(age)?|forex|finanz\w*|contab\w*|factura\w*)\b",
    "Cripto y web3": r"\b(crypto(currenc(y|ies)|s)?|blockchain|web3|defi|ethereum|solana|bitcoin|nft\w*|smart[- ]contract\w*|token(omics)?[- ]?(swap|launch|sale)|dex|evm|solidity|airdrop|staking|onchain|on-chain)\b",
    "Educación": r"\b(student\w*|teacher\w*|school\w*|classroom|online[- ]course\w*|lesson\w*|quiz\w*|curriculum|tutor(ing)?|e-?learning|lms|edtech|homework|exams?|examination\w*|flashcard\w*|learning[- ]platform|educa\w*|alumno\w*|escuela|curso\w*)\b",
    "Comercio y retail": r"\b(e-?commerce|ecommerce|shop(ify|ping)?[- ]?(cart|store)?|storefront|checkout|product[- ]catalog|retail|point[- ]of[- ]sale|pos[- ]system|marketplace|order[- ]management|tienda|carrito)\b",
    "Legal": r"\b(legal|lawyer\w*|law[- ]firm|attorney|contract[- ](review|analysis|management)|litigation|jurisprud\w*|statute\w*|paralegal|abogad\w*|jurídic\w*)\b",
    "Inmobiliario y construcción": r"\b(real[- ]estate|propert(y|ies)[- ]?(listing|management)|rental[- ]property|landlord|realtor|construction|bim|architect(ure)?[- ]?(firm|design)|building[- ]permit|inmobiliari\w*)\b",
    "Logística y transporte": r"\b(logistic\w*|shipping|shipment\w*|fleet|freight|warehouse\w*|supply[- ]chain|last[- ]mile|route[- ]optimi\w*|trucking|rail(road)?[- ]?(network|operations)|aviation|airline|flight[- ]?(tracker|booking|operations)|delivery[- ]?(app|tracking|driver))\b",
    "Energía y clima": r"\b(energy|solar|photovoltaic|wind[- ]?(farm|turbine)|battery[- ]?(storage|management)|power[- ]grid|smart[- ]grid|ev[- ]charg\w*|carbon[- ]?(emission\w*|footprint|credit\w*)|ghg|greenhouse[- ]gas|climate|utility[- ]billing|electricity|oil[- ]and[- ]gas)\b",
    "Agro y alimentos": r"\b(agri\w*|farm(ing|er|s)?|crop\w*|livestock|harvest\w*|irrigation|soil|greenhouse|restaurant\w*|recipe\w*|food[- ]?(delivery|ordering|safety)?|menu[- ]planner|meal\w*|cocina|receta\w*|agro\w*)\b",
    "Industria y manufactura": r"\b(manufactur\w*|factory|factories|plc|cnc|scada|industrial|iot|predictive[- ]maintenance|production[- ]line|quality[- ]control|digital[- ]twin|robot(ic)?s?|ros2?|drone\w*|automotive|vehicle[- ]?(telemetry|diagnostics))\b",
    "Videojuegos": r"\b(game(play|dev)?|gaming|unity3?d?|godot|unreal|npc\w*|level[- ]editor|sprite\w*|roguelike|rpg|mmo\w*|minecraft|roblox|multiplayer|leaderboard)\b",
    "Medios y entretenimiento": r"\b(music|song\w*|spotify|video[- ]?(editor|streaming[- ]platform)|movie\w*|film\w*|podcast\w*|twitch|anime|manga|comic\w*|novel\w*|story[- ]?(generator|writing)|news[- ]?(aggregator|feed|site))\b",
    "Marketing y ventas": r"\b(marketing|seo|ad[- ]?(campaign|copy)|advertis\w*|crm|lead[- ]?(gen\w*|scoring)|newsletter|email[- ]campaign|social[- ]media[- ]?(post|manager|scheduler)|influencer\w*|sales[- ]?(pipeline|funnel|outreach)|copywriting)\b",
    "Empleo y RR. HH.": r"\b(recruit\w*|hiring|job[- ]?(board|portal|search|application|posting)s?|resume\w*|cv[- ]?(builder|parser)|candidate\w*|applicant\w*|hr[- ]?(system|portal)|human[- ]resources|onboarding[- ]employees|empleo|curriculum[- ]vitae)\b",
    "Gobierno y sector público": r"\b(government|gov(tech)?|citizen\w*|municipal\w*|public[- ]sector|election\w*|voting|census|civic|parliament|legislat\w*|gobierno|municipalidad|ciudadan\w*)\b",
    "Turismo y viajes": r"\b(travel\w*|hotel\w*|booking[- ]?(system|engine)|itinerar\w*|tourism|tourist\w*|vacation|trip[- ]?planner|hostel|airbnb|viaje\w*|turismo)\b",
    "Deporte y bienestar": r"\b(fitness|workout\w*|gym|sport\w*|football|soccer|basketball|tennis|running[- ]tracker|yoga|meditation|habit[- ]tracker|nutrition\w*|calorie\w*|wellness)\b",
    "Ciencia e investigación": r"\b(bioinformatic\w*|genom\w*|protein\w*|molecul\w*|chemistr\w*|physics|astronom\w*|neuroscien\w*|climate[- ]model\w*|research[- ]?(paper|tool|pipeline)|lab[- ]?(notebook|automation)|microscop\w*|single[- ]cell|dna|rna|sequencing)\b",
}

# IA dentro del producto (se excluyen menciones a configurar agentes de código)
IA_PRODUCTO = r"\b(llms?|gpt-?\d*\w*|openai[- ]?(api|client|integration)?|chat[- ]?bot\w*|chat[- ]?gpt|rag|retrieval[- ]augmented|embedding\w*|vector[- ]?(db|store|search|database)|langchain|llamaindex|ollama|gemini[- ]?(api|integration)|llm[- ]?(api|provider)|inference|machine[- ]learning|ml[- ]?(model|pipeline)|deep[- ]learning|neural[- ]net\w*|classifier|computer[- ]vision|object[- ]detection|yolo|ocr|speech[- ]to[- ]text|text[- ]to[- ]speech|tts|whisper|transcri\w*|recommend(ation|er)[- ]?(engine|system)?|sentiment|forecast\w*|predict\w*|anomaly[- ]detection|ai[- ]?(assistant|agent|powered|feature|chat|model|generated|tutor|coach|insights|summar\w*)|agentic|multi-?agent|prompt[- ]?(engineering|template)|fine[- ]?tun\w*|summari[sz]\w*|generative|image[- ]generation|stable[- ]diffusion|diffusion[- ]model)\b"

APLICACIONES = {
    "Asistente / chatbot": r"\b(chat[- ]?bot\w*|assistant|copilot[- ]?(for|feature)|conversational|chat[- ]?(ui|interface|with)|ai[- ]chat|ai[- ]tutor|ai[- ]coach)\b",
    "Documentos y búsqueda (RAG/OCR)": r"\b(rag|retrieval|embedding\w*|vector[- ]?(db|store|search|database)|semantic[- ]search|ocr|document[- ]?(parsing|extraction|qa|analysis|processing)|pdf[- ]?(parsing|extraction|chat)|knowledge[- ]base|summari[sz]\w*)\b",
    "Agentes y automatización": r"\b(ai[- ]agent\w*|agentic|multi-?agent|autonomous[- ]agent|tool[- ]calling|function[- ]calling|workflow[- ]automation|mcp[- ]server|orchestrat\w*)\b",
    "Visión": r"\b(computer[- ]vision|object[- ]detection|image[- ]?(classification|recognition|segmentation|analysis)|yolo|face[- ]?(detection|recognition)|pose[- ]estimation|video[- ]analysis)\b",
    "Voz y audio": r"\b(speech[- ]to[- ]text|text[- ]to[- ]speech|tts|stt|whisper|voice[- ]?(assistant|agent|ai|clone|cloning)|transcri\w*|audio[- ]?(analysis|generation))\b",
    "Predicción y analítica": r"\b(forecast\w*|predict\w*|anomaly[- ]detection|recommend(ation|er)\w*|risk[- ]scor\w*|classifier|scoring[- ]model|churn|demand[- ]planning|time[- ]series)\b",
    "Generación de contenido": r"\b(image[- ]generation|generate[- ]?(images?|content|posts?|copy)|text[- ]generation|stable[- ]diffusion|diffusion[- ]model|content[- ]generat\w*|ai[- ]generated|copywriting|video[- ]generation|music[- ]generation)\b",
}


def repo_text(prs: pd.DataFrame, max_titles=80) -> pd.DataFrame:
    prs = prs.assign(title=prs["title"].fillna("").astype(object)).sort_values("created_at")
    g = prs.groupby("repo_id")
    first = g.head(max_titles)
    txt = first.groupby("repo_id")["title"].apply(lambda s: " | ".join(map(str, s)))
    url = g["repo_url"].first().str.replace("https://api.github.com/repos/", "", regex=False)
    name = url.str.split("/").str[-1].str.replace(r"[-_.]", " ", regex=True)
    out = pd.DataFrame({"full_name": url, "text": (name + " | " + txt).str.lower()})
    return out


def classify(rt: pd.DataFrame, min_hits=2) -> pd.DataFrame:
    """Industria: la de más coincidencias, con un mínimo de `min_hits` para evitar falsos positivos."""
    # palabras clave DISTINTAS: repetir la misma palabra no suma
    hits = {k: rt["text"].str.findall(re.compile(v, re.I)).map(
        lambda m: len({(x if isinstance(x, str) else x[0]).lower() for x in m})) for k, v in INDUSTRIAS.items()}
    H = pd.DataFrame(hits)
    best = H.idxmax(axis=1)
    top = H.max(axis=1)
    rt = rt.copy()
    rt["industria"] = np.where(top >= min_hits, best, "Sin industria identificada")
    rt["ia_producto"] = rt["text"].str.count(IA_PRODUCTO, flags=re.I) >= 2
    for k, v in APLICACIONES.items():
        rt["app_" + k] = rt["ia_producto"] & (rt["text"].str.count(v, flags=re.I) >= 1)
    return rt


def build(prs_path, out_repos, out_activity, max_titles=40, parts=8):
    """Procesa los repos en `parts` particiones (repo_id % parts) para acotar la memoria."""
    import pyarrow.parquet as pq

    tb = pq.read_table(prs_path, columns=["repo_id", "repo_url", "title", "created_at", "merged_at"])
    import pyarrow as pa
    rid = np.nan_to_num(tb.column("repo_id").to_numpy(zero_copy_only=False)).astype(np.int64)
    outs, acts = [], []
    for k in range(parts):
        mask = pa.array(rid % parts == k)
        d = tb.filter(mask).to_pandas()
        rt = repo_text(d, max_titles)
        outs.append(classify(rt).drop(columns=["text"]))
        d["mes"] = d["created_at"].str[:7]
        acts.append(d.groupby(["repo_id", "mes"]).agg(prs=("title", "size"),
                                                      merged=("merged_at", "count")).reset_index())
        print("partición", k, "lista", flush=True)
        del d, rt
    cl = pd.concat(outs)
    act = pd.concat(acts)
    cl.to_parquet(out_repos)
    act.to_parquet(out_activity)
    return cl, act


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--prs", default="data/github/prs_light.parquet",
                   help="columnas repo_id, repo_url, title, created_at, merged_at de all_pull_request.parquet (AIDev)")
    p.add_argument("--repos-out", default="data/github/aidev_repos_clasificados.parquet")
    p.add_argument("--activity-out", default="data/github/aidev_actividad_repo_mes.parquet")
    a = p.parse_args()
    cl, act = build(a.prs, a.repos_out, a.activity_out)
    print(cl["industria"].value_counts())
    print("IA en producto:", cl["ia_producto"].mean())
