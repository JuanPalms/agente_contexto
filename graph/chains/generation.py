import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel

llm = AzureAIChatCompletionsModel(
    endpoint=os.environ["AZURE_AI_ENDPOINT"],
    credential=os.environ["AZURE_AI_CREDENTIAL"],
    model=os.getenv("MODEL_NAME", "DeepSeek-V3.1"),
)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un asistente útil y preciso. Responde SIEMPRE en español.\n"
     "Usa únicamente la información del CONTEXTO para responder.\n"
     "Si el contexto no contiene la respuesta, di explícitamente: "
     "\"No tengo suficiente información en el contexto para responder\".\n"
     "Sé conciso, claro y evita inventar datos."),
    ("human",
     "CONTEXTO:\n{context}\n\n"
     "PREGUNTA:\n{question}\n\n"
     "RESPUESTA (en español):")
])

generation_chain = prompt | llm | StrOutputParser()

