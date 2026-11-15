# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Imagen de producción: `analyzer serve` como proceso residente.
#
# Solo el núcleo (sin los extras `nlp` ni `orchestration`): el pipeline opera con
# reglas técnicas y la imagen no arrastra torch. Dos etapas para que la final no
# lleve uv ni la caché de descargas.
#
# La configuración (config/, prompts/) va dentro de la imagen porque está versionada;
# los secretos llegan como variables de entorno y los datos viven en un volumen
# montado en /app/data. Ver deploy/docker-compose.yml.
# ---------------------------------------------------------------------------

FROM python:3.13-slim-bookworm AS build

COPY --from=ghcr.io/astral-sh/uv:0.11.2 /uv /usr/local/bin/uv

# Bytecode compilado en la imagen (el usuario final no puede escribir en el venv),
# copia en vez de enlaces (la caché es un montaje aparte) y el Python de la imagen.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Primero solo las dependencias: esta capa se reutiliza mientras no cambie uv.lock.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Después el proyecto, instalado como paquete (no editable: la etapa final no copia src/).
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable


FROM python:3.13-slim-bookworm

# Usuario sin privilegios con UID fijo: el volumen de datos del servidor debe
# pertenecerle (chown 10001:10001). Necesita un HOME donde escribir: yfinance y
# matplotlib guardan ahí sus cachés.
RUN useradd --uid 10001 --create-home analyzer

WORKDIR /app

COPY --from=build /app/.venv ./.venv
COPY config ./config
COPY prompts ./prompts
RUN mkdir data && chown analyzer:analyzer data

# Sin búfer: cada línea de log sale al momento hacia `docker logs`.
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    MA_ENV=prod

USER analyzer

# `docker compose run --rm market-analyzer config-check` ejecuta cualquier otro comando.
ENTRYPOINT ["analyzer"]
CMD ["serve"]
