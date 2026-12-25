# Build from the repository, so that the workers and the simulator always fit together:
#   docker build -f cloud/worker/Dockerfile -t propagon-worker .
# With --build-arg GPU=1 it also has PyTorch for a graphics card (several GB).
FROM python:3.12-slim
ARG GPU=
WORKDIR /srv
COPY pyproject.toml README.md LICENSE ./
COPY propagon ./propagon
RUN pip install --no-cache-dir ".[fast]" ${GPU:+torch} && rm -rf build propagon pyproject.toml
COPY desktop/propagon_desktop ./desktop/propagon_desktop
COPY bot/propagon_bot ./bot/propagon_bot
COPY cloud/worker/propagon_worker ./worker/propagon_worker
RUN useradd --create-home worker && mkdir -p /home/worker/.cache && chown worker /home/worker/.cache
USER worker
ENV PYTHONPATH=/srv/worker:/srv/desktop:/srv/bot PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    NUMBA_CPU_NAME=generic NUMBA_CPU_FEATURES="" NUMBA_CACHE_DIR=/home/worker/.cache/numba MPLCONFIGDIR=/home/worker/.cache/mpl
# compiles the ray tracer once, so that the first job is as fast as the others; and fails here if anything is missing
RUN python -c "import propagon as pg, numpy as np; from propagon_worker.catalog import catalog; import propagon_worker.job, propagon_bot.tiles; assert len(catalog()['studies']) > 30; \
s = pg.city_grid(2, 2); x = np.linspace(-50, 50, 5); pg.coverage_map(pg.Site([0, 0, 10.0]), x, x, scene=s)"
CMD ["python", "-m", "propagon_worker"]
