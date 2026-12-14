"""Descarga co-ocurrencias anuales entre conceptos de OpenAlex -> npz para el JEPA.

Correr en tu máquina (este script no se pudo probar desde el entorno donde se
escribió porque api.openalex.org no estaba accesible):

    pip install requests numpy tqdm
    python -m tjepa.openalex --email tu@mail.com --level 1 --years 1990 2025 \
        --out data/openalex_l1.npz

Para cada concepto c y año y pide:
    /works?filter=concepts.id:c,publication_year:y&group_by=concepts.id
y se queda con los conteos de los demás conceptos del conjunto.
Con ~290 conceptos de nivel 1 y 36 años son ~10.500 pedidos (~25 min con el
pool "polite"). Usa caché en disco, así que se puede cortar y retomar.

`field` = ancestro de nivel 0 (las ~19 grandes áreas), usado por el baseline
"Tendencia entre campos" y para analizar saltos entre áreas.
Nota: los Concepts de OpenAlex son la taxonomía legacy (hoy recomiendan Topics),
pero siguen asignados a los works y son los mismos que usa arsmagna.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

BASE = "https://api.openalex.org"


def get(url, params, email, cache: Path, retries=5):
    raw = url + json.dumps(params, sort_keys=True)
    key = cache / (hashlib.sha1(raw.encode()).hexdigest() + ".json")
    if key.exists():
        return json.loads(key.read_text())
    params = dict(params, mailto=email)
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504):
                print(f"[{r.status_code}] reintento {i + 1} {params.get('filter', '')}", flush=True)
                time.sleep(min(60, 2 ** i))
                continue
            r.raise_for_status()
            data = r.json()
            key.write_text(json.dumps(data))
            return data
        except requests.RequestException as e:
            print(f"[error] {type(e).__name__} {params.get('filter', '')}", flush=True)
            time.sleep(min(60, 2 ** i))
    raise RuntimeError(f"falló {url} {params}")


def fetch_concepts(level, email, cache):
    out, cursor = [], "*"
    while cursor:
        d = get(f"{BASE}/concepts", {"filter": f"level:{level}", "per_page": 200,
                                     "cursor": cursor,
                                     "select": "id,display_name,level,ancestors,works_count"},
                email, cache)
        out += d["results"]
        cursor = d["meta"].get("next_cursor")
        if not d["results"]:
            break
    return out


def short(cid):
    return cid.rsplit("/", 1)[-1]


def concepts_from_graph(path, level, min_works):
    """Usa la lista de conceptos de arsmagna (data/science_graph.json, formato
    node-link de networkx) en vez de pedirla a la API. El campo de cada concepto
    es su ancestro de nivel 0 según las aristas del grafo."""
    g = json.loads(Path(path).read_text())
    nodes = {n["id"]: n for n in g["nodes"]}
    links = g.get("links") or g.get("edges") or []
    parents = {}
    for e in links:
        a, b = e["source"], e["target"]
        for child, par in ((a, b), (b, a)):
            if nodes.get(par, {}).get("level") == 0 and nodes.get(child, {}).get("level") == level:
                parents.setdefault(child, par)
    out = []
    for cid, n in nodes.items():
        if n.get("level") == level and n.get("works_count", 0) >= min_works:
            anc = [{"id": parents[cid], "level": 0}] if cid in parents else []
            out.append({"id": cid, "display_name": n["name"], "ancestors": anc,
                        "works_count": n["works_count"]})
    return out


def fetch_subfields(years, email, cache, out, workers=12):
    """Modo recomendado: 252 subcampos de OpenAlex (taxonomía Topics).
    Cada pedido (subcampo, año) trae todos los co-subcampos en 1 página,
    mientras que agrupar por concepts.id devuelve miles de grupos por pedido."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    d = get(f"{BASE}/subfields", {"per_page": 200, "select": "id,display_name,field"}, email, cache)
    subs = d["results"]
    if d["meta"]["count"] > 200:
        subs += get(f"{BASE}/subfields", {"per_page": 200, "page": 2,
                                          "select": "id,display_name,field"}, email, cache)["results"]
    ids = [short(s_["id"]) for s_ in subs]
    index = {cid: i for i, cid in enumerate(ids)}
    fields = sorted({s_["field"]["display_name"] for s_ in subs})
    field = np.array([fields.index(s_["field"]["display_name"]) for s_ in subs])
    years = np.arange(years[0], years[1] + 1)
    N, T = len(ids), len(years)
    W = np.zeros((T, N, N), dtype=np.float32)
    jobs = [(t, int(y), i, cid) for t, y in enumerate(years) for i, cid in enumerate(ids)]

    def one(job):
        t, y, i, cid = job
        # OpenAlex limita group_by a 200 grupos (sin página 2). Si un subcampo
        # co-ocurre con más de 200, se pierden los más chicos desde su lado; como
        # W se simetriza con max(W, W^T), el par suele recuperarse desde el otro.
        r = get(f"{BASE}/works", {"filter": f"topics.subfield.id:{cid},publication_year:{y}",
                                  "group_by": "topics.subfield.id", "per_page": 200},
                email, cache, retries=8)
        return job, r.get("group_by", [])

    print(f"{N} subcampos, {len(fields)} campos, {T} años -> {len(jobs)} pedidos")
    with ThreadPoolExecutor(workers) as ex:
        for fut in tqdm(as_completed([ex.submit(one, j) for j in jobs]), total=len(jobs),
                        mininterval=30):
            (t, y, i, cid), rows = fut.result()
            for g in rows:
                j = index.get(short(g["key"]))
                if j is not None and j != i:
                    W[t, i, j] = g["count"]
    W = np.maximum(W, W.transpose(0, 2, 1))
    np.savez_compressed(out, W=W, years=years, field=field,
                        names=np.array([s_["display_name"] for s_ in subs]),
                        ids=np.array(ids), field_names=np.array(fields))
    print("guardado", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--email", required=True)
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--years", type=int, nargs=2, default=(1990, 2025))
    p.add_argument("--min-works", type=int, default=5000,
                   help="descarta conceptos muy chicos")
    p.add_argument("--out", default="data/openalex_subfields.npz")
    p.add_argument("--cache", default="data/.openalex_cache")
    p.add_argument("--taxonomy", choices=["subfields", "concepts"], default="subfields",
                   help="subfields (252, recomendado y rápido) o concepts (legacy, lento)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--graph", default=None,
                   help="data/science_graph.json de arsmagna para tomar de ahí los conceptos")
    a = p.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    if a.taxonomy == "subfields":
        return fetch_subfields(a.years, a.email, cache, a.out, a.workers)

    if a.graph:
        concepts = concepts_from_graph(a.graph, a.level, a.min_works)
    else:
        concepts = [c for c in fetch_concepts(a.level, a.email, cache)
                    if c.get("works_count", 0) >= a.min_works]
    ids = [short(c["id"]) for c in concepts]
    index = {cid: i for i, cid in enumerate(ids)}
    names = [c["display_name"] for c in concepts]
    l0 = sorted({short(an["id"]) for c in concepts for an in c.get("ancestors", [])
                 if an.get("level") == 0})
    l0_idx = {cid: i for i, cid in enumerate(l0)}
    field = np.array([next((l0_idx[short(an["id"])] for an in c.get("ancestors", [])
                            if an.get("level") == 0), -1) for c in concepts])
    field[field < 0] = field.max() + 1

    years = np.arange(a.years[0], a.years[1] + 1)
    N, T = len(ids), len(years)
    W = np.zeros((T, N, N), dtype=np.float32)
    print(f"{N} conceptos de nivel {a.level}, {T} años -> {N * T} pedidos (con caché)")
    for t, y in enumerate(tqdm(years)):
        for i, cid in enumerate(ids):
            cursor = "*"
            while cursor:
                d = get(f"{BASE}/works", {"filter": f"concepts.id:{cid},publication_year:{y}",
                                          "group_by": "concepts.id", "per_page": 200,
                                          "cursor": cursor}, a.email, cache)
                for g in d.get("group_by", []):
                    j = index.get(short(g["key"]))
                    if j is not None and j != i:
                        W[t, i, j] = g["count"]
                cursor = d.get("meta", {}).get("next_cursor")
                if not d.get("group_by"):
                    break
    W = np.maximum(W, W.transpose(0, 2, 1))  # simetriza
    np.savez_compressed(a.out, W=W, years=years, field=field,
                        names=np.array(names), ids=np.array(ids),
                        field_ids=np.array(l0 + ["otros"]))
    print("guardado", a.out)


if __name__ == "__main__":
    main()
