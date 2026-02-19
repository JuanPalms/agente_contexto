from dotenv import load_dotenv
from graph.graph import app

load_dotenv()

if __name__ == "__main__":
    print("RAG IMPLEMENTATION PROFUTURO")
    result = app.invoke(input={
        "question": "Que elementos deben contene los contratos de administración de fondos para el retiro?",
        "retrieval_attempts": 0
    })
    print(result)

