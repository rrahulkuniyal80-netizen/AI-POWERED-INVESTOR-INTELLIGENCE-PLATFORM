from src.generation.llm import get_llm

llm = get_llm()

response = llm.invoke(
    "Explain what an annual report is in two sentences."
)

print(response.content)