import random

import pytest

from search_engine.index import Document, InvertedIndex
from search_engine.trie import PrefixTrie, Suggestion


def test_empty_trie_and_input_validation() -> None:
    trie = PrefixTrie()
    assert len(trie) == 0
    assert "python" not in trie
    assert trie.get_weight("python") == 0
    assert trie.suggest("py") == []
    assert trie.suggest("") == []
    assert trie.suggest("   ") == []
    assert trie.insert("   ") == 0
    assert len(trie) == 0

    with pytest.raises(ValueError, match="weight"):
        trie.insert("python", weight=0)
    with pytest.raises(ValueError, match="top_k"):
        trie.suggest("py", top_k=0)


def test_insert_normalization_and_weight_accumulation() -> None:
    trie = PrefixTrie()
    assert trie.insert("Python", weight=2) == 2
    assert trie.insert("python", weight=3) == 5
    assert trie.insert("Café", weight=4) == 4

    assert len(trie) == 2
    assert "python" in trie
    assert "cafe" in trie
    assert trie.get_weight("PYTHON") == 5
    assert trie.get_weight("café") == 4
    assert trie.suggest("CAF") == [Suggestion(term="cafe", weight=4)]


def test_frequency_ranking_and_lexicographical_tie_breaking() -> None:
    trie = PrefixTrie()
    trie.insert("apply", weight=5)
    trie.insert("application", weight=10)
    trie.insert("apple", weight=5)
    trie.insert("app", weight=5)
    trie.insert("apricot", weight=1)

    assert trie.suggest("ap", top_k=3) == [
        Suggestion(term="application", weight=10),
        Suggestion(term="app", weight=5),
        Suggestion(term="apple", weight=5),
    ]
    assert trie.suggest("app", top_k=10) == [
        Suggestion(term="application", weight=10),
        Suggestion(term="app", weight=5),
        Suggestion(term="apple", weight=5),
        Suggestion(term="apply", weight=5),
    ]
    assert trie.suggest("xyz") == []


def test_best_first_search_matches_brute_force() -> None:
    rng = random.Random(42)
    alphabet = "abcde"
    trie = PrefixTrie()
    weights: dict[str, int] = {}

    for _ in range(1_500):
        length = rng.randint(2, 7)
        word = "".join(rng.choices(alphabet, k=length))
        w = rng.randint(1, 50)
        trie.insert(word, weight=w)
        weights[word] = weights.get(word, 0) + w

    for prefix in ("a", "b", "ab", "cd", "abc", "zzz"):
        expected = [
            Suggestion(term=term, weight=weight)
            for term, weight in sorted(
                ((t, w) for t, w in weights.items() if t.startswith(prefix)),
                key=lambda item: (-item[1], item[0]),
            )[:5]
        ]
        assert trie.suggest(prefix, top_k=5) == expected


def test_from_documents_uses_unstemmed_tokens_and_title_weights() -> None:
    docs = [
        Document(doc_id="d1", title="Computing Systems", body="The computer and computers"),
        Document(doc_id="d2", title="Quantum Physics", body="Quantum computing research"),
    ]
    trie = PrefixTrie.from_documents(docs, title_weight=3, body_weight=1)

    assert trie.get_weight("computing") == 4
    assert trie.get_weight("computer") == 1
    assert trie.get_weight("computers") == 1
    assert "comput" not in trie
    assert "the" not in trie
    assert trie.suggest("comp", top_k=3) == [
        Suggestion(term="computing", weight=4),
        Suggestion(term="computer", weight=1),
        Suggestion(term="computers", weight=1),
    ]


def test_from_index_integration_and_stats() -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="d1", title="Quantum Mechanics", body="Quantum theory"),
            Document(doc_id="d2", title="Quasar Astronomy", body="Bright quasar"),
        ]
    )

    trie = PrefixTrie.from_index(index)
    suggestions = trie.suggest("qua", top_k=2)
    assert [s.term for s in suggestions] == ["quantum", "quasar"]
    assert trie.stats()["num_terms"] == len(trie)
    assert trie.stats()["num_nodes"] > len(trie)
