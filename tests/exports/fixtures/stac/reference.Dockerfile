FROM python:3.12-slim
WORKDIR /opt
COPY constraints.txt /opt/constraints.txt
COPY stormhub /opt/stormhub
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
 && python -m pip install --no-cache-dir -c /opt/constraints.txt /opt/stormhub hecdss==0.1.29 numpy==1.26.4 pandas==2.2.3
# storm-cloud's constraints leave pyarrow (through stac-geoparquet) unpinned, and pyarrow 19 and later refuse
# numpy 1.26.4 at import, which stops stormhub's storm_catalog module from loading; 18.1.0 is the last release
# that accepts it. pyarrow takes no part in the catalog, collection and item JSON.
RUN python -m pip install --no-cache-dir pyarrow==18.1.0 numpy==1.26.4
WORKDIR /work
