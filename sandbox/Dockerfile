FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Create an unprivileged execution account.
RUN groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid sandbox \
       --no-create-home --shell /usr/sbin/nologin sandbox

# Create a dedicated working directory.
WORKDIR /sandbox

RUN chown sandbox:sandbox /sandbox

# Execute all generated code without root privileges.
USER 10001:10001

CMD ["python", "--version"]