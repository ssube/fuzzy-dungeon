# Stage 1: build the Vite/Three.js viewer -> viewer/dist
FROM node:20-slim AS viewer
WORKDIR /viewer
COPY viewer/package.json viewer/package-lock.json ./
RUN npm ci
COPY viewer/ ./
RUN npm run build

# Stage 2: final image — Python sim + built viewer
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
# git is required: relics is installed from a git source via uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# Runtime dependencies only (no dev extra).
COPY pyproject.toml README.md ./
COPY src ./src
COPY maps ./maps
RUN uv sync

# screenshot.py resolves viewer/dist relative to the repo root (_ROOT/viewer/dist).
COPY --from=viewer /viewer/dist ./viewer/dist

CMD ["uv", "run", "dungeon", "--no-viewer"]
