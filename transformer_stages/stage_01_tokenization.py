import re


# This regex keeps words and punctuation as separate tokens.
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def simple_tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())
