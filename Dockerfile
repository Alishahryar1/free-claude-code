# Container image for the Free Claude Code proxy.
# Build:  docker build -t free-claude-code:local .
FROM python:3.14-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY . .
# uv installs the interpreter and dependencies pinned in pyproject.toml / uv.lock
RUN uv sync --frozen --no-dev

# Settings and provider keys live in $HOME/.fcc/.env, keep $HOME on a volume
ENV HOME=/data \
    HOST=0.0.0.0
VOLUME /data
EXPOSE 8082

CMD ["uv", "run", "--no-dev", "fcc-server"]
