---
policy_id: PAY-002
title: Duplicate Charges Policy
category: PAYMENT
related_categories: REFUND
version: "1.1"
last_updated: 2026-11-02
---

# Duplicate Charges Policy

*Lumora Marketplace is a fictional demonstration company. This policy is sample content for a software project and does not describe any real company.*

## Purpose

This policy explains how to handle customers who believe they were charged twice for the same order, and how confirmed duplicate charges are refunded.

## What is, and is not, a duplicate charge

A **duplicate charge** means money was actually taken from the customer's account two or more times for the same order.

The following are **not** duplicate charges:

- **Pending authorisation plus final charge.** A card is authorised at checkout and charged when the order is packed (PAY-001). Some banks show both lines at the same time. The authorisation line disappears by itself within **3 to 5 business days**. No refund is needed.
- **Separate shipments.** An order split into two parcels may be charged in two parts. The two amounts add up to the order total.
- **Two different orders** placed minutes apart (for example after a checkout page timed out). Each is a valid order unless the customer asks to cancel one under CNL-001.

## Confirming a duplicate charge

The agent verifies, using the order number and the last four digits of the card:

1. Two or more **captured** payments exist for the same order, or for two orders the customer confirms were placed in error.
2. The payments have the same amount and a time gap under 24 hours (typical of a timeout or double-click).

Customers are asked for the order number, the date, the amount and the last four digits of the card, never the full card number.

## Resolution

- A confirmed duplicate charge is refunded in full to the **original payment method** within **3 business days** of confirmation.
- The customer's bank may take an additional **5 to 10 business days** to show the refund. Refund timing after Lumora's release is controlled by the bank.
- The customer is sent a confirmation email with a refund reference.
- If the duplicate was caused by two orders placed in error and the second order has already shipped, the customer may either keep it or return it under REF-001; return shipping is free in this case because the duplicate was a checkout error.

## Eligibility and exceptions

- Eligible: any customer with two captured payments for the same order, regardless of how long ago the order was placed, up to **120 days**.
- Not eligible for this process: charges the customer disputes with their bank (the open dispute is handled by Payments Operations as in PAY-001) and charges older than 120 days, which require supervisor review.

## Escalation

- If the customer shows evidence of a duplicate that the agent cannot find in the system, escalate to **Payments Operations** with the date, amount and last four digits of the card.
- If the same customer reports duplicate charges more than twice in 90 days, escalate to Payments Operations for a checkout investigation.
- Refunds above **$200** need supervisor approval before they are issued (see REF-001).
