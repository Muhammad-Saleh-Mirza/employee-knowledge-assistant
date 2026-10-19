from __future__ import annotations

from collections import Counter

from enterprise_rag.retrieval.spellcheck import correct_query

VOCAB = Counter({"employees": 5, "employee": 3, "vacation": 2, "password": 4, "rest": 1, "policy": 2})


def test_corrects_a_misspelled_term():
    fixed, changes = correct_query("how many employes get vacatoin", VOCAB)
    assert fixed == "how many employees get vacation"
    assert changes == {"employes": "employees", "vacatoin": "vacation"}


def test_known_and_stopword_terms_are_left_alone():
    fixed, changes = correct_query("what about the employees", VOCAB)
    assert fixed == "what about the employees"
    assert changes == {}


def test_out_of_vocabulary_words_without_a_close_match_are_left_alone():
    fixed, changes = correct_query("capital of France", VOCAB)
    assert fixed == "capital of France"
    assert changes == {}


def test_short_words_need_a_near_exact_match():
    # "reset" is a real word absent from the corpus; it must not become "rest".
    fixed, _ = correct_query("reset password", VOCAB)
    assert fixed == "reset password"


def test_empty_vocabulary_is_a_noop():
    assert correct_query("employes", Counter()) == ("employes", {})
