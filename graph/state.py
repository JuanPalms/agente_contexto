from typing import List, TypedDict



class GraphState(TypedDict):
  """
  Represents the state of our graph

  Attributes:
    question: The question we are trying to answer
    generation: LLM generation
    documents: List of documents retrieved from the vector database
    retrieval_attempts: Number of times retrieval has been attempted (for retry logic)
  """
  question: str
  generation: str
  documents: List[str]
  retrieval_attempts: int


