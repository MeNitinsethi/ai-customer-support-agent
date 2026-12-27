"""AI Customer Support Agent.

Original, dependency-free implementation:
- Multinomial Naive Bayes intent classification (trained on synthetic tickets)
- TF-IDF FAQ retrieval with citations
- Rule-based escalation guardrails (low confidence, human request,
  sensitive topics, strong negative sentiment, repeated contact)

No real customer data and no external API keys are used anywhere.
All example data in this project is synthetic.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"[a-z0-9']+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "i", "you", "my", "me",
    "to", "of", "for", "and", "or", "in", "on", "it", "this", "that",
    "please", "hi", "hello", "thanks", "thank",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def features(text: str) -> list[str]:
    """Unigrams for intent classification (stemming and bigrams hurt held-out accuracy)."""
    return tokenize(text)


# --------------------------------------------------------------------------
# Intent classification: multinomial Naive Bayes
# --------------------------------------------------------------------------

class NaiveBayesIntentClassifier:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.class_counts: Counter = Counter()
        self.word_counts: dict[str, Counter] = defaultdict(Counter)
        self.vocab: set[str] = set()
        self.total_docs = 0

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayesIntentClassifier":
        for text, label in zip(texts, labels):
            self.class_counts[label] += 1
            self.total_docs += 1
            for tok in features(text):
                self.word_counts[label][tok] += 1
                self.vocab.add(tok)
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        tokens = [t for t in features(text) if t in self.vocab]
        vocab_size = max(len(self.vocab), 1)
        log_scores: dict[str, float] = {}
        for label, doc_count in self.class_counts.items():
            score = math.log(doc_count / self.total_docs)
            total_words = sum(self.word_counts[label].values())
            denom = total_words + self.alpha * vocab_size
            for tok in tokens:
                score += math.log((self.word_counts[label][tok] + self.alpha) / denom)
            log_scores[label] = score
        # Softmax over log scores.
        peak = max(log_scores.values())
        exps = {k: math.exp(v - peak) for k, v in log_scores.items()}
        total = sum(exps.values())
        return {k: v / total for k, v in exps.items()}

    def predict(self, text: str) -> tuple[str, float]:
        probs = self.predict_proba(text)
        label = max(probs, key=probs.get)
        return label, probs[label]


# --------------------------------------------------------------------------
# FAQ retrieval: TF-IDF cosine similarity
# --------------------------------------------------------------------------

@dataclass
class FAQ:
    faq_id: str
    intent: str
    question: str
    answer: str


DEFAULT_FAQS: list[FAQ] = [
    FAQ("FAQ-BILL-01", "billing", "Why was I charged twice for the same plan?",
        "Duplicate charges are usually a temporary authorisation hold that "
        "clears within 5 business days. If both charges settle, contact "
        "billing with the invoice numbers and one will be reversed."),
    FAQ("FAQ-BILL-02", "billing", "How do I download my invoice or receipt?",
        "Invoices are available under Settings, then Billing, then Invoice "
        "history. Each invoice can be downloaded as a PDF."),
    FAQ("FAQ-BILL-03", "billing", "When will my payment method be charged?",
        "Subscriptions renew on the same calendar day each month. A reminder "
        "email is sent 3 days before renewal."),
    FAQ("FAQ-REF-01", "refund", "How long does a refund take to arrive?",
        "Approved refunds return to the original payment method within "
        "5 to 10 business days, depending on the bank."),
    FAQ("FAQ-REF-02", "refund", "What is the refund policy for annual plans?",
        "Annual plans can be refunded in full within 30 days of purchase. "
        "After 30 days, refunds are pro-rated for unused whole months."),
    FAQ("FAQ-ORD-01", "order_status", "How can I track my order delivery?",
        "Use the tracking link in the shipping email, or open Orders in "
        "your account to see live delivery status."),
    FAQ("FAQ-ORD-02", "order_status", "My order is late, what should I do?",
        "If an order is more than 3 business days past its estimate, check "
        "the tracking page first; the carrier can also confirm the depot "
        "location. Support can reship if tracking has not moved for 5 days."),
    FAQ("FAQ-ACC-01", "account_access", "I forgot my password, how do I reset it?",
        "Use the Forgot password link on the sign-in page. A reset link is "
        "emailed and stays valid for 60 minutes."),
    FAQ("FAQ-ACC-02", "account_access", "How do I change the email on my account?",
        "Open Settings, then Account, then Email. Confirm the new address "
        "from the verification message sent to it."),
    FAQ("FAQ-ACC-03", "account_access", "Why is my account locked?",
        "Accounts lock after 5 failed sign-in attempts and unlock "
        "automatically after 30 minutes, or immediately via password reset."),
    FAQ("FAQ-TEC-01", "technical_issue", "The app crashes when I open it, how do I fix it?",
        "Update to the latest version, restart the device, and clear the "
        "app cache. If it still crashes, send the app version and device "
        "model to support."),
    FAQ("FAQ-TEC-02", "technical_issue", "Why is the service running slowly?",
        "Check the status page for incidents first. Local slowness is often "
        "fixed by switching network or clearing cached data."),
    FAQ("FAQ-TEC-03", "technical_issue", "I see an error code when saving, what does it mean?",
        "Error codes starting with E5 are server-side and usually clear "
        "within an hour. E4 codes mean the request needs a correction; the "
        "message next to the code explains which field."),
    FAQ("FAQ-PRO-01", "product_question", "Does the product support team workspaces?",
        "Yes. Team workspaces include shared projects, roles and audit logs "
        "on the Team plan and above."),
    FAQ("FAQ-PRO-02", "product_question", "Is there a free trial available?",
        "Every paid plan includes a 14-day free trial. No card is required "
        "to start."),
    FAQ("FAQ-CAN-01", "cancellation", "How do I cancel my subscription?",
        "Open Settings, then Billing, then Cancel plan. Access continues "
        "until the end of the current billing period."),
    FAQ("FAQ-CAN-02", "cancellation", "Will I lose my data if I cancel?",
        "Data is kept read-only for 90 days after cancellation and can be "
        "exported at any time during that window."),
]


class FAQRetriever:
    def __init__(self, faqs: list[FAQ] | None = None):
        self.faqs = faqs if faqs is not None else list(DEFAULT_FAQS)
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._build()

    def _build(self) -> None:
        docs = [tokenize(f.question + " " + f.answer) for f in self.faqs]
        n = len(docs)
        df: Counter = Counter()
        for doc in docs:
            df.update(set(doc))
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self._vectors = [self._vectorize(doc) for doc in docs]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self._idf.get(t, 0.0)
               for t, c in counts.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, intent: str | None = None,
               top_k: int = 3) -> list[tuple[FAQ, float]]:
        qvec = self._vectorize(tokenize(query))
        scored = []
        for faq, vec in zip(self.faqs, self._vectors):
            score = sum(qvec.get(t, 0.0) * w for t, w in vec.items())
            if intent and faq.intent == intent:
                score *= 1.15  # small same-intent boost, capped below
            scored.append((faq, min(score, 1.0)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


# --------------------------------------------------------------------------
# Escalation guardrails
# --------------------------------------------------------------------------

HUMAN_REQUEST = ("talk to a human", "speak to a person", "real person",
                 "human agent", "talk to someone", "escalate")
SENSITIVE = ("chargeback", "fraud", "stolen card", "legal", "lawyer",
             "court", "data breach", "hacked", "unauthorised charge",
             "unauthorized charge", "police")
STRONG_NEGATIVE = ("furious", "outrageous", "disgusting", "scam",
                   "worst service", "never again", "unacceptable")


@dataclass
class AgentResult:
    intent: str
    confidence: float
    action: str                      # "answer" or "escalate"
    answer: str | None = None
    faq_id: str | None = None
    retrieval_score: float = 0.0
    escalation_reasons: list[str] = field(default_factory=list)
    summary: str = ""


class SupportAgent:
    """Classify, retrieve, then answer only when confident and safe."""

    def __init__(self, classifier: NaiveBayesIntentClassifier,
                 retriever: FAQRetriever | None = None,
                 intent_threshold: float = 0.45,
                 retrieval_threshold: float = 0.18):
        self.classifier = classifier
        self.retriever = retriever or FAQRetriever()
        self.intent_threshold = intent_threshold
        self.retrieval_threshold = retrieval_threshold

    def handle(self, message: str, prior_contacts: int = 0) -> AgentResult:
        text = message.lower()
        intent, confidence = self.classifier.predict(message)
        reasons: list[str] = []

        if any(p in text for p in HUMAN_REQUEST):
            reasons.append("customer requested a human")
        if any(p in text for p in SENSITIVE):
            reasons.append("sensitive topic requires a human")
        if any(p in text for p in STRONG_NEGATIVE):
            reasons.append("strong negative sentiment")
        if prior_contacts >= 2:
            reasons.append("repeated contact on the same issue")
        if confidence < self.intent_threshold:
            reasons.append("low intent confidence")

        hits = self.retriever.search(message, intent=intent, top_k=1)
        faq, score = hits[0] if hits else (None, 0.0)
        if faq is None or score < self.retrieval_threshold:
            reasons.append("no confident FAQ match")

        if reasons:
            return AgentResult(
                intent=intent, confidence=confidence, action="escalate",
                retrieval_score=score, escalation_reasons=reasons,
                summary=(f"Intent={intent} ({confidence:.2f}); "
                         f"reasons: {'; '.join(reasons)}; "
                         f"message: {message[:160]}"),
            )
        return AgentResult(
            intent=intent, confidence=confidence, action="answer",
            answer=faq.answer, faq_id=faq.faq_id, retrieval_score=score,
            summary=f"Answered from {faq.faq_id} for intent={intent}.",
        )
