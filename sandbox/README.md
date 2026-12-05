
# Docker Execution Sandbox

## Overview

The Computational Biology & AI Evaluation Toolkit uses Docker to isolate execution of AI-generated Python code from the Windows host environment.

The sandbox uses a dedicated Python 3.14 image and executes code under an unprivileged Linux user.

## Docker Image

- Image: `bio-ai-sandbox:1.0`
- Base image: `python:3.14-slim`
- Python: 3.14
- Execution user: UID 10001
- Working directory: `/sandbox`

## Security Controls

The execution environment applies the following restrictions:

| Control | Configuration |
|---|---|
| User privileges | Non-root user (10001) |
| Network | Disabled (`--network none`) |
| Memory | 128 MB |
| CPU | 0.5 CPU |
| Processes | Maximum 32 |
| Root filesystem | Read-only |
| Temporary storage | 16 MB tmpfs |
| Linux capabilities | All dropped |
| Privilege escalation | Disabled |

## Build

From the project root:

```powershell
docker build -t bio-ai-sandbox:1.0 ./sandbox
```

## Basic Execution Test

```powershell
docker run --rm bio-ai-sandbox:1.0
```

## Restricted Execution Test

```powershell
docker run --rm --network none --memory 128m --cpus 0.5 --pids-limit 32 --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m --cap-drop ALL --security-opt no-new-privileges --user 10001:10001 bio-ai-sandbox:1.0 python -c "print('Sandbox execution successful')"
```

## Security Considerations

- Generated code must never execute directly on the Windows host.
- The container must not mount host directories or expose the Docker socket.
- Network access must remain disabled during execution.
- Execution timeouts and output limits must be enforced by the execution manager.
- Docker isolation reduces execution risk but is not an absolute security guarantee.
- The image should be reviewed and updated as dependencies and security requirements evolve.

## Development Status

Stage 4.1: Docker sandbox environment created and tested.

Stage 4.2: Secure Python execution manager — pending.
