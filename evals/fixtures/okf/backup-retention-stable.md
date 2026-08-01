---
type: policy
title: Database Backup Retention Policy
description: How long Zephyr platform database backups are retained
resource: /policies/backup-retention
tags: [infrastructure, backups, zephyr]
timestamp: 2026-06-01
status: stable
verified: human
generated: 2026-06-01
---

# Database Backup Retention Policy

The Zephyr platform retains all production database backups for exactly 30 days.
After 30 days, backups are automatically purged by the retention job.

This 30 day retention window applies to all Zephyr production clusters. Requests
for longer retention must go through the compliance team.

Related: [restore runbook](/runbooks/restore.md)
