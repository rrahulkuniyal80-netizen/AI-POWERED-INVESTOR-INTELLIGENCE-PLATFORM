
import re


def extract_amount(answer: str):
    """
    Extract the first monetary amount from an LLM-generated answer.
    Returns the value and its unit.
    """

    if not answer:
        return None

    pattern = r'\$\s*([\d,]+(?:\.\d+)?)\s*(million|billion|thousand)?'

    match = re.search(pattern, answer, re.IGNORECASE)

    if not match:
        return None

    value = float(match.group(1).replace(",", ""))
    unit = (match.group(2) or "").lower()

    multipliers = {
        "thousand": 0.001,
        "million": 1,
        "billion": 1000,
        "": 1
    }

    return value * multipliers[unit]


def calculate_financial_ratios(metrics: dict):
    """
    Calculate financial ratios using values in USD millions.
    """

    revenue = metrics.get("revenue")
    net_income = metrics.get("net_income")
    gross_profit = metrics.get("gross_profit")

    ratios = {}

    if revenue and revenue > 0:
        if gross_profit is not None:
            ratios["gross_profit_margin"] = round(
                (gross_profit / revenue) * 100, 2
            )

        if net_income is not None:
            ratios["net_profit_margin"] = round(
                (net_income / revenue) * 100, 2
            )

    return ratios
