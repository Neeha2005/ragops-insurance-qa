# syntax=docker/dockerfile:1
# Tools image: everything needed to run evaluation, experiments, load tests,
# plots and failure tests from inside Docker (no local Python needed).
# Built on top of the app image (so packages and the embedding model are
# reused) plus the Docker CLI + Compose plugin to drive the stack.
ARG APP_IMAGE=ragops/app:latest
FROM docker:27-cli AS dockercli
FROM ${APP_IMAGE}
USER root
COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=dockercli /usr/local/libexec/docker/cli-plugins/docker-compose /usr/local/libexec/docker/cli-plugins/docker-compose
COPY tools/requirements.txt /tmp/tools-requirements.txt
RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked pip install -r /tmp/tools-requirements.txt
ENV MPLBACKEND=Agg
WORKDIR /work
CMD ["bash"]
