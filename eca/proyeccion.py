"""Proyección de adopción de IA con validación (backtest) e intervalos empíricos.

Es el mismo método que se validó en el proyecto (REPORTE_IA_2030.md):
  - se trabaja en escala logit, donde una curva S de difusión es una recta;
  - se comparan persistencia, tendencia (curva S), tendencia amortiguada y, si se da,
    la pendiente de un sector de referencia;
  - se elige el método con menor error en un backtest de origen móvil sobre la propia serie;
  - los intervalos salen de los errores observados en ese backtest.

Con series cortas (menos de 6 puntos) no hay backtest posible: se usa la pendiente del sector
de referencia si se da, y si no la tendencia amortiguada, con un intervalo por defecto amplio.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 1e-3


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def inv_logit(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def _pendiente(y: np.ndarray, k: int) -> float:
    seg = y[-k:]
    if len(seg) < 2:
        return 0.0
    x = np.arange(len(seg)) - (len(seg) - 1) / 2
    return float((x * (seg - seg.mean())).sum() / (x ** 2).sum())


def _predecir(y: np.ndarray, h: int, metodo: str, k: int, pendiente_ref: float | None) -> float:
    if metodo == "persistencia":
        return y[-1]
    if metodo == "tendencia":
        return y[-1] + _pendiente(y, k) * h
    if metodo == "amortiguada":
        return y[-1] + 0.5 * _pendiente(y, k) * h
    if metodo == "sector":
        return y[-1] + (pendiente_ref or 0.0) * h
    raise ValueError(metodo)


@dataclass
class Proyeccion:
    tabla: pd.DataFrame                 # periodo futuro: p, p10, p90 (proporciones 0–1)
    metodo: str
    backtest: dict                      # método -> error mediano en logit
    n_errores_backtest: int
    advertencias: list = field(default_factory=list)

    def a_dict(self) -> dict:
        t = self.tabla.copy()
        t.index = t.index.astype(str)
        return {"metodo": self.metodo, "backtest_error_mediano_logit": self.backtest,
                "n_errores_backtest": self.n_errores_backtest, "advertencias": self.advertencias,
                "proyeccion": {k: {c: round(float(v), 4) for c, v in r.items()} for k, r in t.iterrows()}}


def proyectar(serie: pd.Series, horizonte: int = 12, k: int = 5, metodo: str = "auto",
              pendiente_ref: float | None = None, frecuencia: str | None = None) -> Proyeccion:
    """Proyecta una serie de adopción (proporciones entre 0 y 1, o porcentajes 0–100).

    serie          valores ordenados en el tiempo; el índice puede ser fechas o etiquetas.
    horizonte      cantidad de períodos a proyectar.
    k              cantidad de períodos recientes para estimar la pendiente.
    pendiente_ref  pendiente en logit **por período** de un sector de referencia (ver
                   `pendiente_sector`). Habilita el método "sector".
    frecuencia     'M', 'Q' o 'A' para generar las fechas futuras si el índice es de fechas.
    """
    s = pd.Series(serie).dropna().astype(float)
    adv = []
    if s.max() > 1.0:
        s = s / 100.0
        adv.append("Los valores parecían porcentajes (máximo > 1): se dividieron por 100.")
    if (s <= 0).any() or (s >= 1).any():
        adv.append("Hay valores en 0% o 100%: se recortaron a [0,1%, 99,9%] para la escala logit.")
    y = logit(s.to_numpy())
    n = len(y)
    metodos = ["persistencia", "tendencia", "amortiguada"] + (["sector"] if pendiente_ref is not None else [])

    # backtest de origen móvil
    errores = {m: [] for m in metodos}
    min_train = 3
    for o in range(min_train, n):
        for h in range(1, min(horizonte, n - o) + 1):
            obs = y[o + h - 1]
            for m in metodos:
                errores[m].append((_predecir(y[:o], h, m, k, pendiente_ref) - obs, h))
    n_err = len(errores["persistencia"])
    bt = {m: (float(np.median([abs(e) for e, _ in v])) if v else None) for m, v in errores.items()}

    if metodo == "auto":
        if n_err >= 5 and n >= 6:
            metodo = min((m for m in metodos if bt[m] is not None), key=lambda m: bt[m])
        else:
            metodo = "sector" if pendiente_ref is not None else "amortiguada"
            adv.append(f"Serie corta ({n} puntos): no alcanza para elegir el método por backtest; "
                       f"se usa '{metodo}'.")

    # intervalos: cuantiles de error (observado - predicho) del método elegido, escalados por horizonte
    res = errores.get(metodo, [])
    if len(res) >= 8:
        z = np.array([-e / np.sqrt(h) for e, h in res])  # error por raíz de período
        q10, q90 = np.quantile(z, [0.10, 0.90])
    else:
        q10, q90 = -0.35, 0.35
        adv.append("Pocos errores de backtest: se usa un intervalo por defecto (±0,35 logit por √período).")

    idx = _indice_futuro(s.index, horizonte, frecuencia)
    filas = []
    for h in range(1, horizonte + 1):
        c = _predecir(y, h, metodo, k, pendiente_ref)
        filas.append(dict(p=inv_logit(c), p10=inv_logit(c + q10 * np.sqrt(h)), p90=inv_logit(c + q90 * np.sqrt(h))))
    tabla = pd.DataFrame(filas, index=idx)
    if metodo == "tendencia" and _pendiente(y, k) > 0:
        adv.append("La tendencia extrapola una curva S sin techo explícito: a horizontes largos puede sobreestimar.")
    return Proyeccion(tabla, metodo, bt, n_err, adv)


def _indice_futuro(idx, horizonte, frecuencia):
    if isinstance(idx, pd.DatetimeIndex) or frecuencia:
        try:
            ult = pd.Timestamp(idx[-1])
            freq = frecuencia or pd.infer_freq(pd.DatetimeIndex(idx)) or "MS"
            freq = {"M": "MS", "Q": "QS", "A": "YS", "Y": "YS"}.get(freq, freq)
            return pd.date_range(ult, periods=horizonte + 1, freq=freq)[1:].strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            pass
    try:
        ult = int(idx[-1])
        return list(range(ult + 1, ult + horizonte + 1))
    except (ValueError, TypeError):
        return [f"+{h}" for h in range(1, horizonte + 1)]


def pendiente_sector(nace: str | list[str], pais: str = "EU27_2020", periodos_por_anio: int = 1) -> float:
    """Pendiente anual en logit del uso de IA en empresas (Eurostat 2021→2025) de uno o más sectores NACE,
    convertida a la frecuencia pedida (12 = mensual, 4 = trimestral)."""
    from .datos import empresas_eurostat

    df = empresas_eurostat()
    naces = [nace] if isinstance(nace, str) else list(nace)
    pend = []
    for c in naces:
        x = df[(df.pais == pais) & (df.nace == c)].set_index("anio")["pct_empresas_ia"] / 100
        if {2021, 2025} <= set(x.index):
            pend.append((logit(x[2025]) - logit(x[2021])) / 4)
    if not pend:
        raise ValueError(f"Sin datos de Eurostat para {naces} en {pais}")
    return float(np.mean(pend)) / periodos_por_anio
