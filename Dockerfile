# Servidor MCP remoto de ECA (streamable HTTP en el puerto 8000, ruta /mcp).
#   docker build -t eca .
#   docker run -p 8000:8000 eca
# Opcional, para clasificar con la API de IA de la organización:
#   docker run -p 8000:8000 -e ECA_LLM_BASE_URL=... -e ECA_LLM_API_KEY=... -e ECA_LLM_MODEL=... eca
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY eca ./eca
RUN pip install --no-cache-dir ".[mcp]"
EXPOSE 8000
CMD ["eca", "mcp", "--http", "--host", "0.0.0.0", "--port", "8000"]
