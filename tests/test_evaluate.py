from app.evaluate import check, citations, has_facts, is_refusal, score_case

BILLING = {"id": "b", "question": "q", "sources": ["billing.md"], "must_include": ["3", "7 days|seven days"]}
OUT_OF_SCOPE = {"id": "o", "question": "q", "sources": [], "must_include": []}


def test_facts_with_alternatives():
    assert has_facts("Retried after 3 and seven days.", ["3", "7 days|seven days"])
    assert not has_facts("Retried after 3 days.", ["3", "7 days|seven days"])


def test_refusals_and_citations():
    assert is_refusal("I don't know based on the documentation.")
    assert is_refusal("The context does not mention a mobile app.")
    assert not is_refusal("Upgrades take effect immediately [billing.md].")
    assert citations("See [billing.md] and [vat.md], again [billing.md].") == ["billing.md", "vat.md"]


def test_answerable_case_scoring():
    good = score_case(BILLING, "After 3 and 7 days [billing.md].", ["billing.md", "vat.md"])
    assert good["retrieval_hit"] and good["correct"] and good["citation_ok"]

    wrong_citation = score_case(BILLING, "After 3 and 7 days [vat.md].", ["billing.md", "vat.md"])
    assert wrong_citation["correct"] and not wrong_citation["citation_ok"]

    missed = score_case(BILLING, "I don't know.", ["vat.md"])
    assert not missed["retrieval_hit"] and not missed["correct"]


def test_out_of_scope_must_be_refused():
    assert score_case(OUT_OF_SCOPE, "I don't know.", ["vat.md"])["correct"]
    assert not score_case(OUT_OF_SCOPE, "The capital of France is Paris.", ["vat.md"])["correct"]


def test_gate_direction_per_metric():
    thresholds = {"answer_accuracy": 0.8, "p95_latency_ms": 1000, "faithfulness": 0.8}
    assert check({"answer_accuracy": 0.9, "p95_latency_ms": 900, "faithfulness": None}, thresholds) == []
    failures = check({"answer_accuracy": 0.7, "p95_latency_ms": 1200}, thresholds)
    assert [f.split(":")[0] for f in failures] == ["answer_accuracy", "p95_latency_ms"]


def test_forbidden_phrases_fail_an_answer():
    case = {"id": "u", "question": "q", "sources": ["users-and-roles.md"],
            "must_include": ["cannot|not able"], "must_not_include": ["can manage users"]}
    assert score_case(case, "No, an Accountant cannot manage users.", ["users-and-roles.md"])["correct"]
    assert not score_case(case, "Yes, an Accountant can manage users. They cannot delete.", [])["correct"]
