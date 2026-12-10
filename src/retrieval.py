"""Поиск фрагментов статьи для следующего этапа проверки."""

import argparse
import json
import math
import re
from collections import Counter

from .paper_loader import load_paper


def tokens(text):
    """Выделяем слова и числа, чтобы 90 и 90.00 совпадали."""
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.casefold())
    words = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", normalized)
    return [word.rstrip("0").rstrip(".") if re.fullmatch(r"\d+\.\d+", word) else word for word in words]


def retrieve(claim, blocks, top_k=5):
    """Вернуть claim и наиболее подходящие исходные блоки по BM25."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")
    if type(top_k) is not int:
        raise ValueError("top_k must be an integer")

    query = set(tokens(claim))
    frequencies = []
    document_counts = Counter()
    for block in blocks:
        searchable = " ".join(str(block.get(key) or "") for key in ("section", "label", "text"))
        counts = Counter(tokens(searchable))
        frequencies.append(counts)
        document_counts.update(counts.keys())

    lengths = [sum(counts.values()) for counts in frequencies]
    average_length = sum(lengths) / max(len(blocks), 1) or 1
    ranked = []
    for index, counts in enumerate(frequencies):
        score = 0.0
        for word in sorted(query.intersection(counts)):
            rarity = math.log1p((len(blocks) - document_counts[word] + 0.5)
                                / (document_counts[word] + 0.5))
            frequency = counts[word]
            length_factor = 0.25 + 0.75 * lengths[index] / average_length
            score += rarity * frequency * 2.2 / (frequency + 1.2 * length_factor)
        if score > 0:
            ranked.append((score, index))

    ranked.sort(key=lambda item: -item[0])
    evidence = []
    for _, index in ranked[:max(0, top_k)]:
        block = blocks[index]
        evidence.append({"bid": block["bid"], "text": block["text"], "page": block.get("page")})
    return {"claim": claim, "evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description="Find relevant blocks in a SciAudit paper.")
    parser.add_argument("article_path")
    parser.add_argument("claim")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    try:
        paper = load_paper(args.article_path)
        result = retrieve(args.claim, paper["blocks"], args.top_k)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
