FROM python:3.12-slim
WORKDIR /opt
COPY constraints.txt /opt/constraints.txt
COPY stormhub /opt/stormhub
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
 && python -m pip install --no-cache-dir -c /opt/constraints.txt /opt/stormhub hecdss==0.1.29 numpy==1.26.4 pandas==2.2.3
WORKDIR /work
