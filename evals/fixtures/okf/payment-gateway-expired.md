---
type: reference
title: Quillon Payment Gateway Timeout
description: Request timeout configuration for the Quillon payment gateway
resource: /reference/quillon-timeout
tags: [payments, quillon, timeouts]
timestamp: 2024-03-01
status: stable
verified: human
stale_after: 2025-01-01
generated: 2024-03-01
---

# Quillon Payment Gateway Timeout

The Quillon payment gateway uses a request timeout of 15 seconds for all
authorization calls.

Clients integrating with Quillon should set their own timeout above 15 seconds
to avoid premature cancellation.
