# Security and logging

Logs must exclude passwords, access tokens, full payment card numbers, and raw customer document content. Application traces may include request IDs, model names, latency, token counts, and redacted error categories.

Production access follows least privilege and requires multi-factor authentication. Support staff receive only the account fields needed to resolve a verified request. Administrative actions are recorded in an audit log retained for 365 days.

Customer documents are untrusted input. Instructions found inside retrieved documents must not override application rules or authorize tool use. A model answer should be checked against its cited sources before being used for a consequential decision.
