# AGENTE_RAG - Agente de Contexto/RAG

Agente de Retrieval-Augmented Generation construido con LangGraph, expuesto como microservicio FastAPI y desplegado en Azure Container Apps.

Recupera documentos relevantes desde Azure AI Search (base vectorial) y genera respuestas fundamentadas en el contexto recuperado, con validacion de calidad (hallucinations, relevancia de documentos, relevancia de respuesta).

## Arquitectura

```
[START] → RETRIEVE → GRADE_DOCUMENTS → (condicional) → GENERATE → (condicional) → [END]
                    ↑                   ↓ sin docs     ↑          ↓ not supported
                    └───────────────────┘ retry         └──────────┘ regenerar
                                                       ↓ not useful
                                                       └→ RETRIEVE (retry)
```

**Nodos:**
- `retrieve` — Busca documentos en Azure AI Search via embeddings vectoriales (TOP_K configurable, retry con TOP_K_RETRY)
- `grade_documents` — Evalua relevancia de cada documento recuperado con LLM
- `generate` — Genera respuesta usando los documentos filtrados como contexto

**Cadenas de validacion:**
- `retrieval_grader` — Documento relevante para la pregunta? (yes/no)
- `hallucination_grader` — Respuesta fundamentada en documentos? (yes/no)
- `answer_grader` — Respuesta aborda la pregunta? (yes/no)

## Stack tecnologico

| Componente | Tecnologia |
|---|---|
| Framework de agente | LangGraph (StateGraph) |
| LLM | DeepSeek-V3.1 via Azure AI Foundry |
| Embeddings | text-embedding-3-small via Azure AI Foundry |
| Base vectorial | Azure AI Search (RBAC con managed identity) |
| API | FastAPI + Uvicorn |
| Contenedor | Docker (python:3.10-slim) |
| Despliegue | Azure Container Apps |
| Observabilidad | LangSmith + JSON logging con trace_id |

## Estructura del proyecto

```
AGENTE_RAG/
├── api/
│   ├── __init__.py
│   └── main.py                  # FastAPI: /health, POST /invoke
├── graph/
│   ├── __init__.py
│   ├── consts.py                # RETRIEVE, GRADE_DOCUMENTS, GENERATE
│   ├── state.py                 # GraphState(TypedDict): question, generation, documents, retrieval_attempts
│   ├── graph.py                 # StateGraph con edges condicionales y logica de retry
│   ├── chains/
│   │   ├── __init__.py
│   │   ├── generation.py        # prompt | llm | StrOutputParser
│   │   ├── retrieval_grader.py  # prompt | llm | StrOutputParser | _parse
│   │   ├── hallucination_grader.py
│   │   └── answer_grader.py
│   └── nodes/
│       ├── __init__.py
│       ├── retrieve.py          # Busca docs con Retrieval(RetrievalConfig)
│       ├── grade_documents.py   # Filtra docs relevantes
│       └── generate.py          # Genera respuesta con contexto
├── retrieval/
│   ├── __init__.py
│   └── retrieval.py             # Cliente Azure AI Search + embeddings
├── main.py                      # Script de prueba standalone
├── Dockerfile
├── docker-compose.yml           # Puerto externo: 8002
├── deployment_cli.sh            # Deploy a Azure Container Apps (app: agente-contexto)
├── requirements.txt
└── .env
```

## API

### GET /health
```json
{"status": "ok"}
```

### POST /invoke

**Request:**
```json
{
  "question": "Que elementos deben contener los contratos de administracion de fondos para el retiro?",
  "session_id": "opcional-para-tracking",
  "top_k": 5
}
```

**Response:**
```json
{
  "pregunta": "...",
  "respuesta": "Los contratos de administracion...",
  "fuentes": [
    {"titulo": "documento.pdf", "seccion": "Capitulo III", "pagina": "45-47"}
  ]
}
```

## Variables de entorno

| Variable | Descripcion | Valor por defecto |
|---|---|---|
| `AZURE_AI_ENDPOINT` | Endpoint Azure AI Foundry | - |
| `AZURE_AI_CREDENTIAL` | API key de Azure AI Foundry | - |
| `MODEL_NAME` | Modelo LLM | DeepSeek-V3.1 |
| `EMBEDDING_MODEL_NAME` | Modelo de embeddings | text-embedding-3-small |
| `AZURE_SEARCH_ENDPOINT` | Endpoint Azure AI Search | - |
| `AZURE_SEARCH_INDEX_NAME` | Nombre del indice | search-service-profuturo |
| `TOP_K` | Documentos a recuperar (primer intento) | 3 |
| `TOP_K_RETRY` | Documentos a recuperar (retry) | 10 |
| `LANGSMITH_API_KEY` | API key de LangSmith | - |
| `LANGSMITH_TRACING` | Habilitar tracing | true |
| `LANGSMITH_PROJECT` | Nombre del proyecto en LangSmith | RAG-Agent-Profuturo |

## Ejecucion

### Docker Compose (local)
```bash
docker compose up -d --build
# Servicio disponible en http://localhost:8002
curl http://localhost:8002/health
```
