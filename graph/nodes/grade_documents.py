from typing import Any, Dict

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState

def grade_documents(state: GraphState) -> Dict[str,Any]:
  """
  Determines whether the retrieved documents are relevant to the question.
  If no documents are relevant and this is the first attempt, we will retry
  retrieval with a higher TOP_K_RETRY.

  Args:
    state (dict): The current graph state

  Return:
    state (dict): Filtered out irrelevant documents
  """
  question = state["question"]
  documents = state["documents"]
  retrieval_attempts = state.get("retrieval_attempts", 1)

  filtered_documents = []

  for d in documents:
    score = retrieval_grader.invoke(
      {"question":question, "document": d.page_content}
    )

    grade = score.binary_score
    if grade.lower() == "yes":
      print("----- EVALUACIÓN: DOCUMENTO RELEVANTE ----")
      filtered_documents.append(d)
    else:
      print("----- EVALUACIÓN: DOCUMENTO NO RELEVANTE ----")

  # Logging para visibilidad
  print(f"----- DOCUMENTOS RELEVANTES: {len(filtered_documents)}/{len(documents)} ----")
  print(f"----- INTENTO DE RETRIEVAL: {retrieval_attempts} ----")

  return {
    "documents": filtered_documents,
    "question": question,
    "retrieval_attempts": retrieval_attempts
  }

    



