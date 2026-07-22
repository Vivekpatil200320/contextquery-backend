# Security Policy

ContextQuery's backend handles document uploads, calls external LLM/embedding providers (NVIDIA NIM), and holds API keys for those providers plus Chroma Cloud.

## Scope

- Ways an uploaded document or query could be used to exfiltrate API keys, environment variables, or other users' data
- Injection via document content or query text that manipulates prompts sent to the LLM
- Authorization gaps between different users' documents/collections

## Reporting

This is a personal/portfolio project. If you find an issue, please open a GitHub issue on this repo, or contact me directly via the email in my GitHub profile for anything you'd rather not disclose publicly first.
