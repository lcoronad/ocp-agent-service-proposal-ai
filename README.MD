# ocp-agent-service-proposal-ai

Agente de Openshift Container Platform para la aplicación de propuestas de Red Hat, para su correcta ejecución se debe tener un llama-stack-server corriendo.

## Setup local

Inicializar el ambiente de Python

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

Instalar las dependencias

```bash
pip install -r requirements.txt
```

Ejecutar localmente

```bash
python ocp_agent_service.py
```

## Generar imagen de contenedor

### Variables
```bash
export USER=lcoronad
export ORGANIZATION_QUAY=lcoronad
export VERSION=1.0.1
```

### Build imagen
```bash
podman build -t ocp-agent-service-proposal-ai .
```

### Run local
```bash
podman run -p 7860:7860 -e LLAMA_STACK_BASE_URL=http://192.168.68.122:8321 -name ocp-agent-service-proposal-ai ocp-agent-service-proposal-ai:latest
```

### Login quay
```bash
podman login -u ${USER} quay.io
```

### tag the local container image and push to quay
```bash
podman tag localhost/ocp-agent-service-proposal-ai quay.io/${ORGANIZATION_QUAY}/ocp-agent-service-proposal-ai:${VERSION}
```

### Push image to quay
```bash
podman push quay.io/${ORGANIZATION_QUAY}/ocp-agent-service-proposal-ai:${VERSION}
```