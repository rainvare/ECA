import asyncio
import json

import numpy as np
import pandas as pd
import pytest

import eca
from eca import datos
from eca.proyeccion import inv_logit


def test_subcampos_y_sectores_existen():
    inv = set(datos.investigacion_subcampos().subcampo)
    eu = set(datos.empresas_eurostat().nace)
    faltan = [(k, s) for k, v in datos.industrias().items() for s in v["subcampos"] if s not in inv]
    assert len(faltan) <= 4, faltan  # algunos subcampos chicos pueden no tener proyección
    for k, v in datos.industrias().items():
        for c in v["nace"]:
            assert c in eu, (k, c)


def test_proyeccion_curva_s_elige_tendencia():
    t = np.arange(24)
    s = pd.Series(inv_logit(-3 + 0.15 * t), index=pd.date_range("2024-01-01", periods=24, freq="MS"))
    p = eca.proyectar(s, horizonte=6)
    assert p.metodo == "tendencia"
    assert (p.tabla.p10 <= p.tabla.p).all() and (p.tabla.p <= p.tabla.p90).all()
    assert p.tabla.p.iloc[-1] > s.iloc[-1]


def test_proyeccion_serie_corta_usa_sector():
    s = pd.Series([0.10, 0.12, 0.15], index=pd.date_range("2025-01-01", periods=3, freq="QS"))
    pend = eca.pendiente_sector("M69-M71", periodos_por_anio=4)
    p = eca.proyectar(s, horizonte=4, pendiente_ref=pend, frecuencia="Q")
    assert p.metodo == "sector"
    assert any("Serie corta" in a for a in p.advertencias)


def test_porcentajes_se_normalizan():
    p = eca.proyectar(pd.Series([10, 12, 15, 18, 22, 25, 30]), horizonte=2)
    assert p.tabla.p.between(0, 1).all()


def test_clasificar_palabras_clave():
    r = eca.clasificar_texto("contract review for a law firm with a chatbot", min_palabras=2)
    assert r["industria"] == "Legal" and r["ia_en_producto"]


def test_benchmark_y_oportunidades():
    b = eca.benchmark("salud")
    assert b["industria"] == "Salud" and b["implementaciones"]
    o = eca.oportunidades("estudio contable: conciliación bancaria y gastos", industria="Finanzas", top=3)
    assert o[0]["industria"] == "Finanzas y seguros"


class _Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


def test_cliente_ia_compatible_openai(monkeypatch):
    llamadas = []

    def fake_post(url, headers, json, timeout):
        llamadas.append(url)
        if url.endswith("/embeddings"):
            return _Resp({"data": [{"index": i, "embedding": [1.0, float(i)]} for i in range(len(json["input"]))]})
        contenido = '{"industria": "Legal", "ia_en_producto": true, "aplicaciones": ["Asistente / chatbot"]}'
        return _Resp({"choices": [{"message": {"content": contenido}}]})

    monkeypatch.setattr("eca.llm.requests.post", fake_post)
    c = eca.ClienteIA(base_url="http://localhost:11434/v1", api_key="", modelo="m", modelo_embeddings="e")
    r = eca.clasificar(["asistente para abogados"], cliente=c)
    assert r[0]["metodo"] == "api_ia" and r[0]["industria"] == "Legal"
    o = eca.oportunidades("algo", cliente=c, top=2)
    assert len(o) == 2
    assert any(u.endswith("/chat/completions") for u in llamadas)


def test_servidor_mcp_expone_herramientas():
    pytest.importorskip("mcp")
    from eca.mcp_server import mcp

    nombres = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"eca_proyectar_adopcion", "eca_benchmark_industria", "eca_oportunidades",
            "eca_clasificar_textos"} <= nombres


def test_cliente_ia_registra_uso(monkeypatch):
    def fake_post(url, headers, json, timeout):
        return _Resp({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

    monkeypatch.setattr("eca.llm.requests.post", fake_post)
    c = eca.ClienteIA(base_url="http://x/v1", api_key="", modelo="m")
    c.chat([{"role": "user", "content": "hola"}])
    assert c.uso["llamadas"] == 1 and c.uso["tokens_entrada"] == 7 and c.uso["tokens_salida"] == 3


def test_nivel_evidencia_y_suavizado():
    assert eca.nivel_evidencia(8, "AIDev")["nivel"] == "señal débil"
    assert eca.nivel_evidencia(4200, "AIDev")["nivel"] == "alta"
    assert eca.suavizar(5, 5, 0.2, prior=0) == 1.0
    assert 0.2 < eca.suavizar(5, 5, 0.2, prior=20) < 0.5
    crudo = eca.cruces("aplicaciones", prior=0, industria="Legal")
    suave = eca.cruces("aplicaciones", prior=20, industria="Legal")
    assert (abs(suave.lift - 1) <= abs(crudo.lift - 1) + 1e-9).all()


def test_alias_de_industrias():
    assert datos.resolver_industria("estudio contable") == "Finanzas y seguros"
    assert datos.resolver_industria("estudio jurídico") == "Legal"


def test_diagnostico_ejecutivo():
    d = eca.diagnostico("legal", pct_adopcion=15, procesos="contratos y expedientes")
    assert d.industria == "Legal" and d.posicion["lectura"] == "por debajo del sector"
    assert any(e["nivel"] == "señal débil" for e in d.evidencia)
    assert d.siguientes_pasos and "Diagnóstico" in d.a_markdown()
    ref = eca.cargar_benchmark(pd.DataFrame({"anio": [2023, 2025], "pct": [0.05, 0.11]}))
    d2 = eca.diagnostico("contabilidad", pct_adopcion=20, referencia=ref)
    assert d2.sector_hoy["pct_empresas_ia"] == 11 and d2.posicion["diferencia_pp"] == 9
    assert eca.pendiente_referencia(ref) > 0


def test_mcp_devuelve_sintesis_y_evidencia():
    pytest.importorskip("mcp")
    from eca.mcp_server import eca_benchmark_industria, eca_diagnostico

    r = eca_diagnostico("clínica", pct_adopcion=10)
    assert r["sintesis"] and r["evidencia"] and r["preguntas_para_el_equipo"]
    b = eca_benchmark_industria("legal")
    assert "Legal" in b["sintesis"] and b["evidencia"]
