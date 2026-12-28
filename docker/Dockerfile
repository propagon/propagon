# Propagon with everything it needs already installed. .github/workflows/docker.yml publishes it with every release as
# ghcr.io/propagon/propagon. To build it yourself, from the repository:
#   docker build -f docker/Dockerfile -t propagon .
FROM python:3.12-slim
LABEL org.opencontainers.image.title="Propagon" \
      org.opencontainers.image.description="Propagon, the open-source 6G channel simulator in Python, with everything installed. Powered by JuliaSpace LLC." \
      org.opencontainers.image.url="https://propagon.github.io" \
      org.opencontainers.image.source="https://github.com/propagon/propagon" \
      org.opencontainers.image.vendor="JuliaSpace LLC" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY pyproject.toml README.md LICENSE /src/
COPY propagon /src/propagon
RUN pip install --no-cache-dir "/src[fast,plot,yaml,cities]" && rm -rf /src
# The home folder is open to everybody, so that `docker run --user` works with any user.
RUN useradd --create-home --uid 1000 propagon && mkdir /work && chown propagon /work
ENV HOME=/home/propagon PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    NUMBA_CACHE_DIR=/home/propagon/.cache/numba MPLCONFIGDIR=/home/propagon/.cache/matplotlib
USER propagon
RUN mkdir -p ~/.cache/propagon && chmod -R a+rwX ~
WORKDIR /work
CMD ["python"]
