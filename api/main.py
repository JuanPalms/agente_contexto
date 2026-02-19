import json
import logging
import time
import traceback
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graph.graph import app as langgraph_app

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Agent API",
    description="Microservicio que expone el agente RAG via HTTP",
    version="0.1.0"
)


class InvokeRequest(BaseModel):
    question: str = Field(..., description="La pregunta a procesar por el agente RAG")
    session_id: str | None = Field(None, description="ID de sesión opcional para tracking")
    top_k: int = Field(5, description="Número de documentos a recuperar", ge=1, le=20)


class Source(BaseModel):
    titulo: str = Field(..., description="Título del documento citado")
    seccion: str | None = Field(None, description="Sección del documento")
    pagina: int | str | None = Field(None, description="Número de página")


class InvokeResponse(BaseModel):
    pregunta: str = Field(..., description="La pregunta original del usuario")
    respuesta: str = Field(..., description="La respuesta generada por el agente")
    fuentes: list[Source] = Field(..., description="Lista de fuentes citadas")
    #raw: dict = Field(..., description="Respuesta completa del LangGraph (para debugging)")


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Mensaje de error")
    trace_id: str = Field(..., description="ID único para rastrear el error")


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/invoke", response_model=InvokeResponse)
async def invoke(request: InvokeRequest):
    trace_id = str(uuid4())
    start_time = time.time()

    try:
        # Preparar input para LangGraph
        graph_input = {
            "question": request.question,
            "retrieval_attempts": 0  # Inicializar contador de intentos
        }

        # Invocar el agente RAG
        result = langgraph_app.invoke(input=graph_input)

        # Calcular latency
        latency_ms = (time.time() - start_time) * 1000

        # Log en formato JSON
        log_entry = {
            "trace_id": trace_id,
            "endpoint": "/invoke",
            "latency_ms": round(latency_ms, 2),
            "question_len": len(request.question),
            "session_id": request.session_id,
            "top_k": request.top_k,
            "status": "success"
        }
        logger.info(json.dumps(log_entry))

        # Extraer respuesta
        answer = result.get("generation", "No se pudo generar una respuesta")
        question = result.get("question", request.question)
        documents = result.get("documents", [])

        # Extraer fuentes de los documentos
        sources = []
        seen_sources = set()  # Para evitar duplicados

        for doc in documents:
            metadata = getattr(doc, 'metadata', {})

            titulo = metadata.get('source_blob') or "Documento sin título"
            
            seccion = metadata.get('section_heading')
            page_start = metadata.get('page_start')
            page_end = metadata.get('page_end')

            # Formato de página: "10" o "10-12" si abarca varias
            if page_start is not None:
                pagina = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
            else:
                pagina = None

            # Crear identificador único para evitar duplicados
            source_id = f"{titulo}_{seccion}_{pagina}"

            if source_id not in seen_sources:
                seen_sources.add(source_id)
                sources.append(Source(
                    titulo=titulo,
                    seccion=seccion,
                    pagina=pagina
                ))

        return InvokeResponse(
            pregunta=question,
            respuesta=answer,
            fuentes=sources,
            raw=result
        )

    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000

        # Log error
        error_log = {
            "trace_id": trace_id,
            "endpoint": "/invoke",
            "latency_ms": round(latency_ms, 2),
            "question_len": len(request.question),
            "session_id": request.session_id,
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }
        logger.error(json.dumps(error_log))

        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "trace_id": trace_id
            }
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
