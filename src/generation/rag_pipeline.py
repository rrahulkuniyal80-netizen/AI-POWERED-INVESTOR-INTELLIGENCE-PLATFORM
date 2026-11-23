
from langchain_core.output_parsers import StrOutputParser
from src.generation.prompts import get_rag_prompt


def generate_answer(retrieved_docs, llm, question: str):

    # 1. Prepare context from retrieved documents
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # 2. Prepare prompt
    prompt = get_rag_prompt()

    # 3. Generate answer
    rag_chain = prompt | llm | StrOutputParser()

    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    # 4. Return answer and source documents
    return {
        "answer": answer,
        "sources": retrieved_docs
    }
