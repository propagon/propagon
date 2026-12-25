# Build from the repository, so that the bot and the simulator always fit together:
#   docker build -f bot/Dockerfile -t propagon-bot .
FROM python:3.12-slim
WORKDIR /srv
COPY pyproject.toml README.md LICENSE ./
COPY propagon ./propagon
COPY bot/requirements.txt ./bot/
RUN pip install --no-cache-dir ".[fast]" -r bot/requirements.txt && rm -rf build propagon pyproject.toml
COPY bot/propagon_bot ./bot/propagon_bot
RUN useradd --create-home bot && mkdir -p /home/bot/.cache && chown bot /home/bot/.cache
USER bot
# compiled code for any processor: the machine that builds the image is not the one that runs it
ENV NUMBA_CPU_NAME=generic NUMBA_CPU_FEATURES="" PYTHONUNBUFFERED=1 MPLCONFIGDIR=/home/bot/.cache/mpl NUMBA_CACHE_DIR=/home/bot/.cache/numba
WORKDIR /srv/bot
# compiles the ray tracer once, so that the first job of a new machine is as fast as the others
RUN python -c "import propagon as pg, numpy as np; s = pg.city_grid(2, 2); x = np.linspace(-50, 50, 5); \
pg.coverage_map(pg.Site([0, 0, 10.0]), x, x, scene=s)" 2>/dev/null
CMD ["python", "-m", "propagon_bot"]
