
from src.retrieval.retriever import retrieve_hybrid
from src.generation.rag_pipeline import generate_answer
from src.analysis.financial_metrics import extract_amount,calculate_financial_ratios

def get_analysis_questions(company: str, reporting_year: int):
    year = reporting_year

    return {
        "revenue": f"What was {company}'s total revenue in {year}?",
        "net_income": f"What was {company}'s net income in {year}?",
        "gross_profit": f"What was {company}'s total gross profit in {year}?",
        "operating_cash_flow": (
            f"What was {company}'s net cash provided by "
            f"operating activities in {year}?"
        ),
        "total_assets": f"What were {company}'s total assets in {year}?",
        "total_liabilities": (
            f"What were {company}'s total liabilities in {year}?"
        ),
        "financial_risks": (
            f"What are the major financial risks identified by "
            f"{company} in its {year} annual report?"
        ),
        "future_outlook": (
            f"What does {company}'s management say about its future outlook "
            f"in its {year} annual report?"
        )
    }



def generate_investor_analysis(
    company: str,
    vector_store,
    bm25_retriever,
    llm,
    reporting_year: int = 2024
):
    questions = get_analysis_questions(company, reporting_year)

    # Update questions for the requested reporting year
    questions = {
        key: question.replace("2024", str(reporting_year))
        for key, question in questions.items()
    }

    results = {}

    for metric, question in questions.items():

        print(f"Analyzing {metric}...")

        retrieved_docs = retrieve_hybrid(
            vector_store=vector_store,
            bm25_retriever=bm25_retriever,
            query=question,
            k=5
        )

        result = generate_answer(
            retrieved_docs=retrieved_docs,
            llm=llm,
            question=question
        )

        results[metric] = {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    # Extract numerical financial metrics
    financial_metrics = {}

    for metric in ["revenue", "net_income", "gross_profit",
                   "operating_cash_flow", "total_assets",
                   "total_liabilities"]:

        answer = results[metric]["answer"]
        financial_metrics[metric] = extract_amount(answer)

    # Calculate financial ratios
    financial_ratios = calculate_financial_ratios(
        financial_metrics
    )

    return {
        "company": company,
        "reporting_year": reporting_year,
        "results": results,
        "financial_metrics": financial_metrics,
        "financial_ratios": financial_ratios
    }

