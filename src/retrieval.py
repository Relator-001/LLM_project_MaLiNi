"""BM25 over every article block. Tables are always returned whole."""
import math
import re
from collections import Counter


def words(text):
    return re.findall(r'\w+', text.casefold())


def retrieve(paper, queries, top_k=10):
    blocks = paper['blocks']
    documents = [Counter(words(block.get('section', '') + ' ' + block['text'])) for block in blocks]
    lengths = [sum(document.values()) for document in documents]
    mean_length = sum(lengths) / max(1, len(lengths)) or 1
    frequency = Counter(term for document in documents for term in document)
    query = set(words(' '.join(queries)))
    scores = []
    for index, document in enumerate(documents):
        score = 0.0
        for term in query:
            count = document[term]
            inverse = math.log(1 + (len(blocks) - frequency[term] + 0.5) / (frequency[term] + 0.5))
            score += inverse * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * lengths[index] / mean_length))
        scores.append(score)
    ranked = sorted(range(len(blocks)), key=lambda index: (-scores[index], blocks[index]['bid']))
    selected = set(ranked[:top_k])
    # Include adjacent captions/paragraphs so a table keeps its metric definitions.
    for index in list(selected):
        for neighbor in (index - 1, index + 1):
            if 0 <= neighbor < len(blocks):
                selected.add(neighbor)
    return [block for index, block in enumerate(blocks) if index in selected]

