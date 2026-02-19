import os
from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

from graph.chains.retrieval_grader import retrieval_grader, GradeDocuments
from graph.chains.generation import generation_chain
from retrieval import Retrieval, RetrievalConfig
from graph.state import GraphState
from graph.chains.hallucination_grader import hallucination_grader, GradeHallucinations

retrieval_config = RetrievalConfig(
    azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
    azure_search_index_name=os.getenv("AZURE_SEARCH_INDEX_NAME", "ingestion-pipeline"),
    embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small"),
)

retriever = Retrieval(retrieval_config)

top_k = int(os.getenv("TOP_K"))

def test_retrieval_grader_answer_yes() -> None:
  question = "Cuantas veces al año tienen que enviar las AFORES los estados de cuenta al domicilio que indiquen los trabajadores?"
  docs = retriever.invoke(question, top_k=top_k)
  doc_txt = docs[0].page_content
  print(doc_txt)

  res : GradeDocuments = retrieval_grader.invoke(
    {"question": question, "document": doc_txt}
  )

  assert res.binary_score == "yes"

def test_retrieval_grader_answer_no()-> None:
  question = "Cuantas veces al año tienen que enviar las AFORES los estados de cuenta al domicilio que indiquen los trabajadores?"
  docs = retriever.invoke(question, top_k=top_k)
  doc_txt = docs[0].page_content
  print(doc_txt)

  res : GradeDocuments = retrieval_grader.invoke(
    {"question": "Como hacer pizza de peperoni", "document": doc_txt}
  )

  assert res.binary_score == "no"

def test_generation_chain()-> None:
  question = "Cuantas veces al año tienen que enviar las AFORES los estados de cuenta al domicilio que indiquen los trabajadores?"
  docs = retriever.invoke(question, top_k=top_k)
  generation = generation_chain.invoke({"context": docs, "question": question})
  pprint(generation)


def test_hallucination_grader_answer_yes()-> None:
  question = "Cuantas veces al año tienen que enviar las AFORES los estados de cuenta al domicilio que indiquen los trabajadores?"
  docs = retriever.invoke(question, top_k=top_k)
  generation = generation_chain.invoke({"context": docs, "question": question})
  res : GradeHallucinations = hallucination_grader.invoke(
    {"documents": docs, "generation": generation}
  )
  assert res.binary_score

def test_hallucination_grader_answer_no()-> None:
  question = "Cuantas veces al año tienen que enviar las AFORES los estados de cuenta al domicilio que indiquen los trabajadores?"
  docs = retriever.invoke(question, top_k=top_k)
  res : GradeHallucinations = hallucination_grader.invoke(
    {"documents": docs, "generation": "La pizza de peperoni se hace con harina, tomate y peperoni"}
  )
  assert not res.binary_score


#top_k = os.environ.get("TOP_K", 5)

# def retrieve(state: GraphState, top_k: int = 5) -> Dict[str, Any]:
#    question = state.get("question", "")
#    
#    documents = retriever.invoke(question, top_k=top_k)
#    return {"documents": documents, "question": question}