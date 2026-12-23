"""Seven ready-to-use customer messages for the demo library.

These are inputs only. The "topic" is a browsing hint for the person choosing a sample; it is not
an expected classification, and nothing here is used to decide what the agents answer. The
category, the retrieved evidence, the reply and the verification result all come from the
workflow.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    key: str
    title: str
    topic: str
    description: str
    message: str


SAMPLES: tuple[Sample, ...] = (
    Sample(
        key="damaged-refund",
        title="Damaged product / refund",
        topic="Refund",
        description="A refund request after a damaged delivery: eligibility and steps.",
        message=(
            "I received my order today, but the product arrived damaged. The packaging was also "
            "torn when I received it. I would like to request a refund. Could you please explain "
            "the refund eligibility requirements and the steps I need to follow?"
        ),
    ),
    Sample(
        key="order-cancellation",
        title="Order cancellation",
        topic="Order",
        description="Cancelling before delivery, and whether any cancellation charge applies.",
        message=(
            "I placed an order yesterday, but I no longer need the product. I would like to cancel "
            "the order before it is delivered. Could you please explain whether cancellation is "
            "possible and whether any cancellation charges will apply?"
        ),
    ),
    Sample(
        key="failed-payment",
        title="Failed payment",
        topic="Payment",
        description="A failed transaction where the money was still deducted from the account.",
        message=(
            "I attempted to pay for my order, but the payment transaction failed. However, the "
            "amount has already been deducted from my bank account. I have not received an order "
            "confirmation either. Could you please help me understand how this issue can be "
            "resolved?"
        ),
    ),
    Sample(
        key="delayed-delivery",
        title="Delayed delivery",
        topic="Delivery",
        description="An order past its expected date with tracking that has not moved.",
        message=(
            "My order was expected to arrive by the scheduled delivery date, but I have still not "
            "received it. The tracking information has not changed for several days. Could you "
            "please explain what I should do and how I can get an update on my delivery?"
        ),
    ),
    Sample(
        key="missing-invoice",
        title="Missing invoice",
        topic="Invoice",
        description="A completed purchase with no invoice, needed for personal records.",
        message=(
            "I recently completed a purchase, but I have not received an invoice for my order. I "
            "need the invoice for my personal records. Could you please explain how I can download "
            "or request a copy of the invoice?"
        ),
    ),
    Sample(
        key="change-shipping-address",
        title="Change shipping address",
        topic="Shipping address",
        description="An old address entered by mistake on an order that has not shipped yet.",
        message=(
            "I recently placed an order, but I accidentally entered my old shipping address. The "
            "order has not been delivered yet. Could you please help me understand whether I can "
            "update the delivery address and what steps I need to follow?"
        ),
    ),
    Sample(
        key="refund-status",
        title="Refund status follow-up",
        topic="Refund",
        description="A returned item that was approved for a refund which has not arrived.",
        message=(
            "I returned a product recently and was informed that I was eligible for a refund. "
            "However, I have not received the refund in my bank account yet. Could you please "
            "explain the usual refund process and how I can check the status of my refund?"
        ),
    ),
)


def by_title(title: str | None) -> Sample | None:
    return next((s for s in SAMPLES if s.title == title), None)
