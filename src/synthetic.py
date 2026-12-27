"""Synthetic support tickets. No real customer data.

Train and test templates are deliberately disjoint phrasings, so the
evaluation measures generalisation to unseen wording rather than
memorisation of the same sentences.
"""

from __future__ import annotations

import random

INTENTS = ["billing", "refund", "order_status", "account_access",
           "technical_issue", "product_question", "cancellation"]

TRAIN_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged twice this month for my subscription",
        "Where can I download the invoice for last month",
        "My card was billed on the wrong date",
        "The payment amount on my receipt looks incorrect",
        "Why is there an extra charge on my bill",
        "Send me a copy of my billing statement",
    ],
    "refund": [
        "I want a refund for my annual plan",
        "How long will my refund take to reach my bank",
        "Please return my money for the unused months",
        "Refund policy for a plan bought last week",
        "I cancelled and expect my payment back",
    ],
    "order_status": [
        "Where is my order, it has not arrived yet",
        "Track my delivery please, order number {n}",
        "My package is late by four days",
        "When will my shipment be delivered",
        "The tracking page shows no movement",
    ],
    "account_access": [
        "I forgot my password and cannot sign in",
        "My account is locked after failed login attempts",
        "How do I change the email address on my account",
        "The password reset link never arrived",
        "I cannot access my account anymore",
    ],
    "technical_issue": [
        "The app crashes every time I open it",
        "Everything is loading very slowly today",
        "I get an error code when I try to save",
        "The page freezes after I click submit",
        "Sync is not working between my devices",
    ],
    "product_question": [
        "Does your product support team workspaces",
        "Is there a free trial for the team plan",
        "Can I export my data to a spreadsheet",
        "What integrations do you offer with chat tools",
        "Do you have a mobile app for tablets",
    ],
    "cancellation": [
        "How do I cancel my subscription",
        "I want to close my account and stop renewing",
        "Cancel my plan at the end of this month",
        "Will I lose my data if I cancel",
        "Stop my membership from renewing automatically",
    ],
}

# Extra training vocabulary diversity (still disjoint from test sentences).
TRAIN_TEMPLATES["billing"] += [
    "The payment taken from my card is wrong",
    "Two payments appear on my statement for one plan",
    "I need a tax invoice for my records",
]
TRAIN_TEMPLATES["refund"] += [
    "Please give my money back for this purchase",
    "Reimburse me for the service I did not use",
    "The repayment has not reached my bank account",
]
TRAIN_TEMPLATES["order_status"] += [
    "My parcel has still not been delivered",
    "Has my purchase been shipped or dispatched",
    "Delivery was expected yesterday and nothing arrived",
]
TRAIN_TEMPLATES["technical_issue"] += [
    "The application closes on startup every time",
    "Pages load extremely slowly since yesterday",
    "Saving my work produces an error message",
]
TRAIN_TEMPLATES["cancellation"] += [
    "End my membership and do not renew it",
    "I am leaving the service, close everything down",
    "Turn off automatic renewal on my account plan",
]
TRAIN_TEMPLATES["product_question"] += [
    "Can colleagues collaborate in a shared workspace",
    "Is a trial available before I pay",
]
TRAIN_TEMPLATES["account_access"] += [
    "Sign in rejects my password every time",
    "I am locked out of my account",
]

# Held-out phrasings: different sentence shapes, some shared keywords.
TEST_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "There are two identical payments on my statement",
        "Need the tax invoice PDF for accounting",
        "You billed my card a week earlier than usual",
        "The amount taken from my card does not match the plan price",
    ],
    "refund": [
        "Money back please, I barely used the service",
        "Still waiting for the repayment to hit my account",
        "Can I get reimbursed for the remaining period",
    ],
    "order_status": [
        "Parcel still not here, expected on Monday",
        "Delivery estimate passed and nothing has turned up",
        "Has my purchase been dispatched yet",
    ],
    "account_access": [
        "Locked out after typing the wrong password",
        "Sign in keeps rejecting my credentials",
        "Need to move my account to a new email address",
    ],
    "technical_issue": [
        "Application closes itself on startup",
        "Screens take forever to load since the update",
        "Saving throws an error every single time",
    ],
    "product_question": [
        "Can several colleagues share one workspace",
        "Do you offer a trial before paying",
        "Is spreadsheet export included in the basic plan",
    ],
    "cancellation": [
        "End my subscription please, do not renew",
        "I am leaving, how do I shut the account down",
        "Turn off auto renewal for my membership",
    ],
}

FILLERS = ["", " Please help.", " This is urgent.", " Thanks in advance.",
           " I need this sorted today."]


def _generate(templates: dict[str, list[str]], per_intent: int,
              rng: random.Random) -> list[dict]:
    rows = []
    for intent, options in templates.items():
        for _ in range(per_intent):
            text = rng.choice(options).format(n=rng.randint(1000, 9999))
            text += rng.choice(FILLERS)
            rows.append({"text": text, "intent": intent})
    rng.shuffle(rows)
    return rows


def generate_train(per_intent: int = 60, seed: int = 42) -> list[dict]:
    return _generate(TRAIN_TEMPLATES, per_intent, random.Random(seed))


def generate_test(per_intent: int = 40, seed: int = 7) -> list[dict]:
    return _generate(TEST_TEMPLATES, per_intent, random.Random(seed))


# Labelled escalation probes: (message, prior_contacts, should_escalate)
ESCALATION_PROBES: list[tuple[str, int, bool]] = [
    ("I want to talk to a human about my bill", 0, True),
    ("There is an unauthorised charge and I suspect fraud", 0, True),
    ("This is outrageous, the worst service ever, refund me", 0, True),
    ("My order is late again", 3, True),
    ("asdf qwer zxcv blorp", 0, True),
    ("Where can I download my invoice", 0, False),
    ("How do I cancel my subscription", 0, False),
    ("I forgot my password", 0, False),
    ("Does the product support team workspaces", 0, False),
    ("How long does a refund take", 0, False),
]

# Labelled FAQ retrieval probes: (query, expected faq_id)
FAQ_PROBES: list[tuple[str, str]] = [
    ("charged twice for the same plan", "FAQ-BILL-01"),
    ("download invoice receipt pdf", "FAQ-BILL-02"),
    ("refund arrive bank days", "FAQ-REF-01"),
    ("track order delivery shipping", "FAQ-ORD-01"),
    ("forgot password reset link", "FAQ-ACC-01"),
    ("account locked failed attempts", "FAQ-ACC-03"),
    ("app crashes open fix update", "FAQ-TEC-01"),
    ("free trial fourteen days", "FAQ-PRO-02"),
    ("cancel subscription billing period", "FAQ-CAN-01"),
    ("lose data cancel export ninety days", "FAQ-CAN-02"),
]
