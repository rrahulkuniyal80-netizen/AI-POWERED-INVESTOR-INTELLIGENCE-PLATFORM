from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def get_llm():
    llm = ChatGroq(
        model_name="openai/gpt-oss-20b",
        temperature=0
    )

    return llm