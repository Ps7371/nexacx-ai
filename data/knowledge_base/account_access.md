---
policy_id: ACC-001
title: Account Access and Security Policy
category: ACCOUNT
version: "1.3"
last_updated: 2026-10-12
---

# Account Access and Security Policy

*Lumora Marketplace is a fictional demonstration company. This policy is sample content for a software project and does not describe any real company.*

## Purpose

This policy explains how customers sign in, recover access to their Lumora account, and how support agents verify identity before changing account details.

## Signing in and lockouts

- Customers sign in with their registered email address and password. Two-factor authentication (2FA) is optional but recommended.
- After **5 consecutive failed sign-in attempts** the account is locked for **15 minutes**. The lock clears automatically; agents cannot shorten it.
- If a customer sees "account suspended" rather than a temporary lock, the account was flagged by the Security team and the ticket must be escalated (see Escalation).

## Password reset

- A password reset link is sent to the registered email address and is valid for **30 minutes**. Each new request invalidates earlier links.
- If the reset email does not arrive, the customer should check spam folders and confirm the email address. Agents may resend the link once the customer's identity is verified.
- Agents never set, read, or ask for a customer's password. Customers must never share passwords or 2FA codes with support.

## Two-factor authentication

- Customers who lose their 2FA device can use one of their **10 single-use backup codes**.
- If no backup codes remain, 2FA is removed only after full identity verification (below) and a mandatory **24-hour waiting period** during which a notice is sent to the registered email.

## Changing email address or personal details

- Changing the registered email requires confirmation from **both** the old and the new address.
- If the customer no longer has access to the old address, the request is escalated to the Security team for manual verification, which takes up to **3 business days**.

## Identity verification for support requests

Before an agent changes any account detail, the customer must provide three items: the registered email address, a recent order number, and the last four digits of a payment card used on the account.

## Account deletion

- Customers may request deletion from account settings or through support.
- There is a **14-day cooling-off period** in which the request can be cancelled by signing in.
- After the cooling-off period, personal data is deleted within **30 days**. Invoices and tax records are retained for **7 years** as described in INV-001.
- Accounts with open orders or unresolved refunds cannot be deleted until those are completed.

## Eligibility and exceptions

- Only the account holder may request changes. Third parties, including family members, need the account holder's written consent and still must pass verification.
- Exception: a customer reporting a compromised account may skip the waiting periods for locking the account; locking is always allowed immediately.

## Escalation

- Suspected account takeover (unknown orders, changed email, password reset not requested by the customer): lock the account immediately and escalate to the **Security team within 1 hour**.
- Failed verification, lost access to the registered email, or suspended accounts: escalate to the Security team.
- Unauthorised orders on a compromised account are handled under PAY-001 and REF-001 after the Security team confirms the takeover.
