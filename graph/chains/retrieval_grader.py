import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel

llm = AzureAIChatCompletionsModel(
    endpoint=os.environ["AZURE_AI_ENDPOINT"],
    credential=os.environ["AZURE_AI_CREDENTIAL"],
    model=os.getenv("MODEL_NAME", "DeepSeek-V3.1"),
)

class GradeDocuments(BaseModel):
  """
  Binary score for relevance check on retrieved documents
  """
  binary_score: str = Field(
    description="Los documentos son relevantes para la pregunta, 'yes' o 'no'."
  )


def _parse_grade_documents(text: str) -> GradeDocuments:
    clean = text.strip().lower().rstrip(".")
    score = "yes" if clean.startswith("yes") else "no"
    return GradeDocuments(binary_score=score)


system = """
Eres un evaluador que determina si un documento recuperado es relevante para la pregunta del usuario.
Se te dará una pregunta y un documento recuperado.
Si el documento contiene palabra(s) clave o significado semántico relacionado con la pregunta, califícalo como relevante.
Responde ÚNICAMENTE con 'yes' o 'no'. No incluyas explicaciones.
"""

grade_prompt = ChatPromptTemplate.from_messages(
  [
    ("system", system),
    ("human","Documento recuperado: \n\n {document} \n\n Pregunta del usuario: \n\n {question}"),
  ]
)

retrieval_grader = grade_prompt | llm | StrOutputParser() | _parse_grade_documents

