"""Cliente para la API de IA de la organización (cualquier endpoint compatible con OpenAI).

Funciona con proveedores en la nube y con modelos locales que exponen la misma interfaz
(Ollama, vLLM, LM Studio, LiteLLM, Azure OpenAI, OpenRouter, etc.). Se configura con variables
de entorno o argumentos:

    ECA_LLM_BASE_URL     p. ej. https://api.openai.com/v1  ·  http://localhost:11434/v1 (Ollama)
    ECA_LLM_API_KEY      clave de la organización (vacía para modelos locales)
    ECA_LLM_MODEL        modelo de chat
    ECA_EMBED_MODEL      modelo de embeddings (opcional)

La librería nunca envía datos a ningún lado salvo que se cree un ClienteIA y se lo pase
explícitamente a una función.
"""
from __future__ import annotations

import json
import os
import re

import requests


class ClienteIA:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, modelo: str | None = None,
                 modelo_embeddings: str | None = None, timeout: int = 60):
        self.base_url = (base_url or os.environ.get("ECA_LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("ECA_LLM_API_KEY", "")
        self.modelo = modelo or os.environ.get("ECA_LLM_MODEL")
        self.modelo_embeddings = modelo_embeddings or os.environ.get("ECA_EMBED_MODEL")
        self.timeout = timeout
        if not self.modelo:
            raise ValueError("Falta el modelo: pasá `modelo=` o definí ECA_LLM_MODEL.")

    def _post(self, ruta: str, cuerpo: dict) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        r = requests.post(f"{self.base_url}/{ruta}", headers=h, json=cuerpo, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def chat(self, mensajes: list[dict], temperatura: float = 0.0, json_mode: bool = False) -> str:
        cuerpo = {"model": self.modelo, "messages": mensajes, "temperature": temperatura}
        if json_mode:
            cuerpo["response_format"] = {"type": "json_object"}
        try:
            r = self._post("chat/completions", cuerpo)
        except requests.HTTPError:
            if not json_mode:
                raise
            cuerpo.pop("response_format")  # algunos servidores no soportan el modo JSON
            r = self._post("chat/completions", cuerpo)
        return r["choices"][0]["message"]["content"]

    def chat_json(self, mensajes: list[dict]) -> dict:
        txt = self.chat(mensajes, json_mode=True)
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            raise ValueError(f"La respuesta no contiene JSON: {txt[:200]}")
        return json.loads(m.group(0))

    def embeddings(self, textos: list[str]) -> list[list[float]]:
        if not self.modelo_embeddings:
            raise ValueError("Falta el modelo de embeddings: pasá `modelo_embeddings=` o definí ECA_EMBED_MODEL.")
        r = self._post("embeddings", {"model": self.modelo_embeddings, "input": textos})
        return [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]


def cliente_desde_entorno() -> ClienteIA | None:
    """Devuelve un ClienteIA si ECA_LLM_MODEL está definido; si no, None."""
    return ClienteIA() if os.environ.get("ECA_LLM_MODEL") else None
