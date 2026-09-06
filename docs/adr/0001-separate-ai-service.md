# ADR 0001: Deploy AI as a separate service

- Status: Accepted
- Context: AI dependencies and scaling differ from the Spring Boot business backend.
- Decision: Keep the business system as a modular monolith and deploy this FastAPI AI
  capability as an independently versioned internal service.
- Consequence: Service authentication, API contracts and distributed observability are
  required between the two deployments.

