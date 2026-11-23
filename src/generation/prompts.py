from langchain_core.prompts import ChatPromptTemplate

def get_rag_prompt():
    prompt = ChatPromptTemplate.from_template("""
    You are a financial research assistant.

    Answer the question using ONLY the provided context.

    If the answer is not available in the context,
    clearly say that you don't have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    return prompt