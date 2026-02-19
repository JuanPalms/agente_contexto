import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from pydantic import BaseModel, Field
from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel

llm = AzureAIChatCompletionsModel(
    endpoint=os.environ["AZURE_AI_ENDPOINT"],
    credential=os.environ["AZURE_AI_CREDENTIAL"],
    model=os.getenv("MODEL_NAME", "DeepSeek-V3.1"),
)


class GradeHallucinations(BaseModel):
  """
  Binary score for hallucination present in generation answer.
  """
  binary_score : bool = Field(
    description = "La respuesta está fundamentada en los hechos, 'yes' o 'no'"
  )


def _parse_hallucination(text: str) -> GradeHallucinations:
    clean = text.strip().lower().rstrip(".")
    return GradeHallucinations(binary_score=clean.startswith("yes"))


system = """
Eres un evaluador que determina si una generación del LLM está fundamentada en / respaldada por un conjunto de documentos.
'Yes' significa que la respuesta está fundamentada en / respaldada por el conjunto de hechos.
Responde ÚNICAMENTE con 'yes' o 'no'. No incluyas explicaciones.
"""

hallucination_prompt = ChatPromptTemplate.from_messages(
  [
    ("system", system),
    ("human", "Conjunto de hechos: \n\n {documents} \n\n Generación del LLM: {generation}"),
  ]
)

hallucination_grader: RunnableSequence = hallucination_prompt | llm | StrOutputParser() | _parse_hallucination