import re


REGULATIONS = {
    "gdpr": "32016R0679",
    "general data protection": "32016R0679",
    "dora": "32022R2554",
    "digital operational resilience": "32022R2554",
    "eu ai act": "32024R1689",
    "ai act": "32024R1689",
    "1689": "32024R1689",
}


def route_query(query: str) -> dict[str, list[str]]:
    text = query.lower()
    celex_ids = list(dict.fromkeys(re.findall(r"\b\d{5}[A-Z]\d{4}\b", query.upper())))
    for mention, celex_id in REGULATIONS.items():
        if mention in text and celex_id not in celex_ids:
            celex_ids.append(celex_id)
    return {"celex_ids": celex_ids}
