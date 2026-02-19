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


class GradeAnswer(BaseModel):
  binary_score : bool = Field(
    description="La respuesta aborda la pregunta, 'yes' o 'no'"
  )


def _parse_answer(text: str) -> GradeAnswer:
    clean = text.strip().lower().rstrip(".")
    return GradeAnswer(binary_score=clean.startswith("yes"))


system = """
Eres un evaluador que determina si una respuesta aborda / resuelve la pregunta.
'Yes' significa que la respuesta resuelve la pregunta.
Responde ÚNICAMENTE con 'yes' o 'no'. No incluyas explicaciones.
"""

answer_prompt = ChatPromptTemplate.from_messages(
  [
    ("system", system),
    ("human", "Pregunta del usuario: \n\n {question} \n\n Generación del LLM: {generation}"),
  ]
)

answer_grader: RunnableSequence = answer_prompt | llm | StrOutputParser() | _parse_answer