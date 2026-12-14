"""IA en el producto medida por librerías: dependencias declaradas en cada repo.

Para cada repositorio clasificado por industria (tjepa/github_cruces.py) y una muestra
de referencia sin industria, se descargan desde GitHub (rama por defecto, HEAD) los
manifiestos de dependencias más comunes y se extraen los nombres de paquetes:

  package.json, requirements.txt, pyproject.toml          (raíz)
  backend/requirements.txt, frontend/package.json         (estructura frecuente)

Las librerías de IA se agrupan en familias (LIBRERIAS). Un repo "usa IA en el producto"
si declara al menos una. Es una medida más directa que los títulos de PR: dice qué
construye el repo, no cómo se escribió.

Limitaciones: estado actual del repo (no histórico); solo Python y JavaScript/TypeScript;
manifiestos en otras carpetas (monorepos) no se ven.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

ARCHIVOS = ["package.json", "requirements.txt", "pyproject.toml",
            "backend/requirements.txt", "frontend/package.json"]

# Familias de librerías de IA (nombres normalizados en minúscula; '*' = prefijo)
LIBRERIAS = {
    "API de modelos de lenguaje": [
        "openai", "anthropic", "@anthropic-ai/sdk", "google-generativeai", "google-genai",
        "@google/genai", "@google/generative-ai", "mistralai", "@mistralai/mistralai", "cohere",
        "cohere-ai", "groq", "groq-sdk", "together", "together-ai", "replicate", "ollama",
        "litellm", "ai", "@ai-sdk/*", "@openrouter/*", "openrouter", "huggingface-hub",
        "@huggingface/inference", "vertexai", "@google-cloud/vertexai", "boto3-bedrock",
        "@aws-sdk/client-bedrock-runtime", "deepseek", "xai-sdk", "@azure/openai"],
    "Orquestación y agentes": [
        "langchain*", "@langchain/*", "langgraph*", "llama-index*", "llamaindex", "crewai*",
        "autogen*", "pyautogen", "ag2", "semantic-kernel", "haystack-ai", "farm-haystack", "dspy*",
        "pydantic-ai*", "@mastra/*", "agno", "smolagents", "mcp", "fastmcp",
        "@modelcontextprotocol/sdk", "openai-agents", "@openai/agents", "instructor", "guidance",
        "promptflow", "langfuse", "langsmith"],
    "RAG y bases vectoriales": [
        "chromadb", "chroma*", "pinecone*", "@pinecone-database/pinecone", "qdrant-client",
        "@qdrant/js-client-rest", "weaviate-client", "weaviate-ts-client", "faiss-cpu", "faiss-gpu",
        "faiss", "pgvector", "lancedb", "@lancedb/lancedb", "pymilvus", "sentence-transformers",
        "rank-bm25", "unstructured", "pypdf", "docling", "llama-parse", "tiktoken"],
    "ML clásico y deep learning": [
        "torch", "tensorflow", "tensorflow-cpu", "keras", "scikit-learn", "sklearn", "xgboost",
        "lightgbm", "catboost", "jax", "flax", "transformers", "diffusers", "accelerate", "peft",
        "onnxruntime", "onnxruntime-web", "@tensorflow/tfjs", "@xenova/transformers",
        "@huggingface/transformers", "prophet", "statsforecast", "pytorch-lightning", "lightning",
        "optuna", "mlflow", "spacy", "nltk", "gensim", "brain.js", "ml5"],
    "Visión y voz": [
        "opencv-python", "opencv-python-headless", "opencv-contrib-python", "ultralytics",
        "mediapipe", "@mediapipe/*", "openai-whisper", "faster-whisper", "whisper*", "elevenlabs",
        "@elevenlabs/*", "deepgram-sdk", "@deepgram/sdk", "pytesseract", "tesseract.js",
        "easyocr", "paddleocr", "face-recognition", "face-api.js", "@vladmandic/face-api",
        "speechrecognition", "pyttsx3", "gtts", "assemblyai", "torchvision", "torchaudio",
        "timm", "segment-anything", "insightface"],
}


def _norm(name: str) -> str:
    return re.sub(r"[_.]", "-", name.strip().lower()) if not name.startswith("@") else name.strip().lower()


def _matchers():
    out = []
    for fam, libs in LIBRERIAS.items():
        for lib in libs:
            n = _norm(lib.rstrip("*")) if not lib.startswith("@") else lib.rstrip("*").lower()
            out.append((fam, n, lib.endswith("*")))
    return out


MATCH = _matchers()


def familias(deps: list[str]) -> dict:
    fams = {}
    for d in deps:
        dn = _norm(d)
        for fam, n, pref in MATCH:
            if (dn.startswith(n) if pref else dn == n):
                fams.setdefault(fam, set()).add(dn)
    return {k: sorted(v) for k, v in fams.items()}


# ------------------------------------------------------------------ parsing
def parse_package_json(txt):
    try:
        j = json.loads(txt)
    except Exception:
        return []
    out = []
    for k in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        if isinstance(j.get(k), dict):
            out += list(j[k].keys())
    return out


REQ_LINE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._\-]*)(\[.*?\])?\s*([<>=!~;@ ]|$)")


def parse_requirements(txt):
    out = []
    for line in txt.splitlines():
        line = line.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        m = REQ_LINE.match(line)
        if m:
            out.append(m.group(1))
    return out


def parse_pyproject(txt):
    out = []
    # PEP 621: dependencies = ["x>=1", ...] y optional-dependencies
    for block in re.findall(r"dependencies\s*=\s*\[(.*?)\]", txt, flags=re.S):
        out += [m.group(1) for m in re.finditer(r"[\"']\s*([A-Za-z0-9][A-Za-z0-9._\-]*)", block)]
    # Poetry: [tool.poetry.dependencies] x = "^1"
    for sec in re.findall(r"\[tool\.poetry\.(?:group\.\w+\.)?(?:dev-)?dependencies\](.*?)(?:\n\[|\Z)", txt, flags=re.S):
        out += re.findall(r"^\s*([A-Za-z0-9][A-Za-z0-9._\-]*)\s*=", sec, flags=re.M)
    return [d for d in out if d.lower() != "python"]


PARSERS = {"package.json": parse_package_json, "requirements.txt": parse_requirements,
           "pyproject.toml": parse_pyproject}


# ------------------------------------------------------------------ descarga
def fetch_repo(session, full_name, retries=4):
    deps, found = [], []
    for path in ARCHIVOS:
        url = f"https://raw.githubusercontent.com/{full_name}/HEAD/{path}"
        for i in range(retries):
            try:
                r = session.get(url, timeout=30)
            except requests.RequestException:
                time.sleep(2 ** i)
                continue
            if r.status_code == 200:
                deps += PARSERS[path.split("/")[-1]](r.text)
                found.append(path)
                break
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** (i + 2)))
                continue
            break
    return full_name, found, sorted({_norm(d) for d in deps})


def fetch_all(full_names, workers=32):
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_repo, s, fn) for fn in full_names]
        for k, f in enumerate(as_completed(futs)):
            fn, found, deps = f.result()
            rows.append(dict(full_name=fn, archivos=found, dependencias=deps))
            if k % 2000 == 0:
                print(k, "repos", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--repos", default="data/github/aidev_repos_clasificados.parquet")
    p.add_argument("--muestra-ref", type=int, default=6000)
    p.add_argument("--out", default="data/github/dependencias_repos.parquet")
    a = p.parse_args()
    cl = pd.read_parquet(a.repos)
    ind = cl[cl["industria"] != "Sin industria identificada"]
    ref = cl[cl["industria"] == "Sin industria identificada"].sample(a.muestra_ref, random_state=0)
    sel = pd.concat([ind, ref])
    df = fetch_all(sel["full_name"].tolist())
    df = df.merge(sel[["full_name", "industria", "ia_producto"]].reset_index(), on="full_name")
    df["familias_ia"] = df["dependencias"].map(lambda d: json.dumps(familias(d), ensure_ascii=False))
    df.to_parquet(a.out)
    print("listo", len(df), "repos;", (df["archivos"].map(len) > 0).mean().round(3), "con algún manifiesto")
