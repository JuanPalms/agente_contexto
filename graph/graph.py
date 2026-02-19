from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from graph.chains.answer_grader import answer_grader
from graph.chains.hallucination_grader import hallucination_grader
from graph.consts import RETRIEVE, GRADE_DOCUMENTS, GENERATE
from graph.nodes import retrieve, grade_documents, generate
from graph.state import GraphState

load_dotenv()

def decide_to_retry_or_generate(state: GraphState) -> str:
  """
  Determina si debemos hacer retry de retrieval o continuar a generación.

  Args:
    state (GraphState): Estado actual del grafo

  Returns:
    str: "generate" si hay documentos o ya se hizo retry, "retrieve" para retry
  """
  documents = state["documents"]
  retrieval_attempts = state.get("retrieval_attempts", 1)

  # Si hay documentos relevantes, continuar a generación
  if len(documents) > 0:
    print(f"----- DECISIÓN: HAY {len(documents)} DOCUMENTOS RELEVANTES, IR A GENERAR -----")
    return "generate"

  # Si no hay documentos pero es el primer intento, hacer retry con TOP_K_RETRY
  if retrieval_attempts == 1:
    print("----- DECISIÓN: SIN DOCUMENTOS RELEVANTES, HACER RETRY CON TOP_K_RETRY -----")
    return "retrieve"

  # Si ya se hizo retry y aún no hay documentos, continuar igual
  # (el modelo generará una respuesta indicando que no encontró información)
  print("----- DECISIÓN: SIN DOCUMENTOS DESPUÉS DE RETRY, CONTINUAR A GENERAR -----")
  return "generate"


def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
  """
  Determina la calidad de la generación y si necesita regenerarse.

  Args:
    state (GraphState): Estado actual del grafo

  Returns:
    str: "useful", "not useful", o "not supported"
  """
  question = state["question"]
  documents = state["documents"]
  generation = state["generation"]
  retrieval_attempts = state.get("retrieval_attempts", 1)

  score = hallucination_grader.invoke(
    {"documents":documents, "generation": generation}
  )
  if hallucination_grade := score.binary_score:
    print("-------------GENERATION IS GROUNDED IN DOCUMENTS------------")
    score = answer_grader.invoke({"question":question, "generation": generation})
    if answer_grade := score.binary_score:
      print("-------------GENERATION ADDRESSES QUESTION------------")
      return "useful"
    else:
      print("-------------GENERATION DOES NOT ADDRESS QUESTION------------")
      # Si ya hicimos retry, no volver a buscar (evitar loop infinito)
      if retrieval_attempts >= 2:
        print("-------------YA SE HIZO RETRY, TERMINAR------------")
        return "useful"  # Terminar aunque no sea perfecta
      return "not useful"
  else:
    print("-------------GENERATION NOT GROUNDED IN DOCUMENTS------------")
    # Si ya hicimos retry, regenerar en lugar de buscar de nuevo
    if retrieval_attempts >= 2:
      print("-------------YA SE HIZO RETRY, REGENERAR------------")
      return "not supported"
    return "not supported"



workflow = StateGraph(GraphState)
workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(GENERATE, generate)

workflow.set_entry_point(RETRIEVE)
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)

# Después de evaluar documentos, decidir si hacer retry o continuar
workflow.add_conditional_edges(
  GRADE_DOCUMENTS,
  decide_to_retry_or_generate,
  {
    "retrieve": RETRIEVE,  # Retry con TOP_K_RETRY
    "generate": GENERATE   # Continuar a generación
  }
)

# Después de generar, evaluar calidad y decidir siguiente paso
workflow.add_conditional_edges(
  GENERATE,
  grade_generation_grounded_in_documents_and_question,
  {
    "not supported": GENERATE,  # Regenerar
    "useful": END,              # Terminar
    "not useful": RETRIEVE      # Volver a buscar (solo si no se hizo retry)
  },
)

# Edge de fallback
workflow.add_edge(GENERATE, END)

app = workflow.compile()

app.get_graph().draw_mermaid_png(output_file_path="graph.png")


