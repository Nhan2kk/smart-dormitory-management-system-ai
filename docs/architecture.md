# Architecture

The Spring Boot application owns users, authorization and operational dormitory data.
This service owns AI orchestration and the regulation knowledge index. Source documents
remain the system of record; vector entries are reproducible derived data.

Embeddings and answer generation use the Gemini API. The API key is injected at runtime
and never stored in source control. MongoDB Atlas stores document metadata, vector chunks
and interaction history; it does not generate answers.

## Current scope

1. Authorized document ingestion and versioning.
2. Regulation retrieval.
3. Grounded answers with document, section and page citations.
4. Refusal when retrieved evidence is insufficient and outside-scope answers are disabled.
   When outside-scope answers are enabled, a response without matching evidence is labeled
   as general information and cannot claim to verify dormitory-specific rules.
5. Interaction history and user feedback for offline evaluation.
6. Role-aware operational database queries through the Spring-owned tool registry. Business tools
   are preferred; a caller-specific entity/field allowlist enables structured Criteria queries.
   Full-set aggregates are separate from display limits. The AI service validates numeric evidence
   and never executes SQL or connects to the operational database. See [evaluation](chat-database-evaluation.md).

## Trust boundaries

- Browser clients should call Spring Boot rather than call this service directly.
- Local development can disable service authentication.
- Staging and production must enable the shared service token or replace it with mTLS.
- Retrieved document text is untrusted data and is never interpreted as an instruction.
- Secrets belong only in `.env` or the deployment secret manager.

## Future scope

Electricity/water queries and anomaly detection must be added as separate modules. They
must obtain authorized operational data through the Spring Boot API and must not be
implemented inside the regulation RAG module.
