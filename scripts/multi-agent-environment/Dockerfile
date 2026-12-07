#minimal debian linux env image
FROM python:3.12-slim-bookworm 
#same version I have on host
ARG OPENHANDS_VERSION=1.58.1 
# Install relevant tools tmux, grep, curl, git, build-essnetial.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git tmux ripgrep ca-certificates curl build-essential \
    && rm -rf /var/lib/apt/lists/* 

RUN python -m venv /opt/openhands \
    && /opt/openhands/bin/pip install --no-cache-dir \
    "openhands-agent-server==${OPENHANDS_VERSION}" \
    "openhands-sdk==${OPENHANDS_VERSION}" \
    "openhands-tools==${OPENHANDS_VERSION}" \
    "pytest"
# Keep OpenHands separate from task dependency environments.
ENV PATH="/opt/openhands/bin:${PATH}"
# agent user added, as well as two directories one for the code and one for openhands server
RUN useradd --create-home --uid 1000 agent \
    && mkdir -p /workspace/repo /workspace/runtime \
    && chown -R agent:agent /workspace
USER agent
WORKDIR /workspace/runtime

CMD ["/opt/openhands/bin/python", "-m", "openhands.agent_server", "--host", "0.0.0.0", "--port", "8000"]