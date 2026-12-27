import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from support_agent import FAQRetriever, NaiveBayesIntentClassifier, SupportAgent
from synthetic import ESCALATION_PROBES, FAQ_PROBES, generate_test, generate_train


def make_agent():
    train = generate_train()
    clf = NaiveBayesIntentClassifier().fit(
        [r["text"] for r in train], [r["intent"] for r in train])
    return SupportAgent(clf), clf


def test_intent_accuracy_on_held_out_phrasings():
    _, clf = make_agent()
    test = generate_test()
    correct = sum(clf.predict(r["text"])[0] == r["intent"] for r in test)
    assert correct / len(test) >= 0.80


def test_confidence_is_a_probability():
    _, clf = make_agent()
    probs = clf.predict_proba("Where is my invoice")
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert all(0.0 <= p <= 1.0 for p in probs.values())


def test_faq_retrieval_top1():
    retriever = FAQRetriever()
    hits = sum(1 for q, expected in FAQ_PROBES
               if retriever.search(q, top_k=1)[0][0].faq_id == expected)
    assert hits >= 8


def test_answer_includes_citation():
    agent, _ = make_agent()
    result = agent.handle("Where can I download my invoice")
    assert result.action == "answer"
    assert result.faq_id == "FAQ-BILL-02"
    assert result.answer


def test_human_request_escalates():
    agent, _ = make_agent()
    result = agent.handle("I want to talk to a human about my bill")
    assert result.action == "escalate"
    assert any("human" in r for r in result.escalation_reasons)


def test_sensitive_topic_escalates():
    agent, _ = make_agent()
    result = agent.handle("There is an unauthorised charge, possible fraud")
    assert result.action == "escalate"


def test_repeated_contact_escalates():
    agent, _ = make_agent()
    result = agent.handle("My order is late again", prior_contacts=3)
    assert result.action == "escalate"


def test_gibberish_escalates_instead_of_guessing():
    agent, _ = make_agent()
    result = agent.handle("asdf qwer zxcv blorp")
    assert result.action == "escalate"


def test_escalation_probes():
    agent, _ = make_agent()
    for message, prior, should in ESCALATION_PROBES:
        escalated = agent.handle(message, prior_contacts=prior).action == "escalate"
        assert escalated == should, message


def test_no_answer_without_faq_match():
    agent, _ = make_agent()
    result = agent.handle("What is the weather like tomorrow in Paris")
    assert result.action == "escalate"
    assert result.answer is None
