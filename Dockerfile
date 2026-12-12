FROM node:22-alpine AS frontend

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM node:22-slim AS node_runtime

FROM bde2020/hadoop-base:2.0.0-hadoop3.2.1-java8 AS hadoop

FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash procps openssh-client ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=node_runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=hadoop /opt/hadoop-3.2.1 /opt/hadoop-3.2.1
COPY --from=hadoop /etc/hadoop /etc/hadoop
COPY --from=hadoop /usr/lib/jvm/java-8-openjdk-amd64 /usr/lib/jvm/java-8-openjdk-amd64

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=frontend /frontend/dist /frontend-dist

WORKDIR /app
ENV JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
ENV HADOOP_HOME=/opt/hadoop-3.2.1
ENV HADOOP_CONF_DIR=/etc/hadoop
ENV PATH=/opt/hadoop-3.2.1/bin:/opt/hadoop-3.2.1/sbin:$PATH

EXPOSE 8501
