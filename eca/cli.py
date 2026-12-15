"""Línea de comandos de ECA.

    eca proyectar adopcion.csv --periodo mes --valor pct --horizonte 12 --frecuencia M --industria Salud
    eca benchmark "Legal" --pais ES
    eca oportunidades --descripcion "Estudio contable con 40 empleados..." [--industria Finanzas] [--api]
    eca clasificar textos.txt [--api]
    eca posicionar 35 --industria "Marketing y ventas"
    eca diagnostico "estudio jurídico" --adopcion 15 --procesos "contratos y expedientes"
    eca mcp                  # stdio
    eca mcp --http --port 8000   # remoto
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def _print(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(prog="eca", description="ECA: proyección y oportunidades de IA para tu organización")
    sp = p.add_subparsers(dest="cmd", required=True)

    a = sp.add_parser("proyectar", help="proyecta una serie de adopción (CSV)")
    a.add_argument("csv")
    a.add_argument("--periodo", default="periodo")
    a.add_argument("--valor", default="valor")
    a.add_argument("--horizonte", type=int, default=12)
    a.add_argument("--frecuencia", default="M", choices=["M", "Q", "A"])
    a.add_argument("--industria", default=None, help="industria de referencia para series cortas")
    a.add_argument("--pais", default="EU27_2020")

    b = sp.add_parser("benchmark", help="evidencia de una industria")
    b.add_argument("industria")
    b.add_argument("--pais", default="EU27_2020")

    c = sp.add_parser("oportunidades", help="implementaciones posibles")
    c.add_argument("--descripcion", default=None)
    c.add_argument("--industria", default=None)
    c.add_argument("--top", type=int, default=5)
    c.add_argument("--api", action="store_true", help="usar la API de IA configurada (embeddings)")

    d = sp.add_parser("clasificar", help="clasifica textos (uno por línea)")
    d.add_argument("archivo")
    d.add_argument("--api", action="store_true", help="usar la API de IA configurada")

    e = sp.add_parser("posicionar", help="compara tu % de adopción con tu sector")
    e.add_argument("pct", type=float)
    e.add_argument("--industria", required=True)
    e.add_argument("--pais", default="EU27_2020")

    sp.add_parser("industrias", help="lista de industrias")
    m = sp.add_parser("mcp", help="inicia el servidor MCP (stdio, o HTTP con --http)")
    m.add_argument("--http", action="store_true", help="servidor remoto (streamable HTTP) en /mcp")
    m.add_argument("--host", default="127.0.0.1")
    m.add_argument("--port", type=int, default=8000)

    g = sp.add_parser("diagnostico", help="diagnóstico ejecutivo de tu organización")
    g.add_argument("industria")
    g.add_argument("--adopcion", type=float, default=None, help="%% de equipos o procesos que ya usan IA")
    g.add_argument("--procesos", default=None, help="descripción libre de los procesos principales")
    g.add_argument("--pais", default="EU27_2020")
    g.add_argument("--referencia", default=None, help="CSV propio con columnas anio,pct (reemplaza a Eurostat)")
    g.add_argument("--json", action="store_true", help="salida JSON en lugar de Markdown")

    args = p.parse_args(argv)
    from .llm import cliente_desde_entorno

    if args.cmd == "proyectar":
        from . import datos
        from .proyeccion import pendiente_sector, proyectar

        df = pd.read_csv(args.csv)
        s = pd.Series(df[args.valor].to_numpy(), index=pd.to_datetime(df[args.periodo]))
        pref = None
        if args.industria:
            naces = datos.industrias()[datos.resolver_industria(args.industria)]["nace"]
            if naces:
                pref = pendiente_sector(naces, args.pais, {"M": 12, "Q": 4, "A": 1}[args.frecuencia])
        _print(proyectar(s, args.horizonte, pendiente_ref=pref, frecuencia=args.frecuencia).a_dict())
    elif args.cmd == "benchmark":
        from .oportunidades import benchmark

        _print(benchmark(args.industria, args.pais))
    elif args.cmd == "oportunidades":
        from .oportunidades import oportunidades

        _print(oportunidades(args.descripcion, args.industria, cliente_desde_entorno() if args.api else None, args.top))
    elif args.cmd == "clasificar":
        from .clasificar import clasificar

        textos = [t.strip() for t in open(args.archivo, encoding="utf-8") if t.strip()]
        _print(clasificar(textos, cliente_desde_entorno() if args.api else None))
    elif args.cmd == "posicionar":
        from .oportunidades import posicionar

        _print(posicionar(args.pct, args.industria, args.pais))
    elif args.cmd == "industrias":
        from . import datos

        print("\n".join(datos.industrias()))
    elif args.cmd == "diagnostico":
        from .diagnostico import diagnostico
        from .evidencia import cargar_benchmark

        ref = cargar_benchmark(args.referencia) if args.referencia else None
        d = diagnostico(args.industria, args.adopcion, args.procesos, args.pais, ref)
        _print(d.a_dict()) if args.json else print(d.a_markdown())
    elif args.cmd == "mcp":
        from .mcp_server import main as run

        run(args.http, args.host, args.port)


if __name__ == "__main__":
    sys.exit(main())
