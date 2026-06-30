# Deployment Guide

## Local Development

```bash
# 1. Start infrastructure services
make docker-up

# 2. Install dependencies
make install

# 3. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 4. Run database migrations
make migrate

# 5. Start the API server
make dev

# 6. Start the frontend
cd frontend && npm install && npm run dev
```

## Docker Compose (Recommended for Development)

The `docker-compose.yml` starts:
- **Qdrant** (vector store) on port 6333
- **PostgreSQL** (memory/sessions) on port 5432
- **Redis** (caching) on port 6379
- **Kafka + Zookeeper** (message queue) on port 9092
- **OpenSearch** (keyword search) on port 9200

```bash
docker-compose up -d
docker-compose logs -f  # Follow logs
docker-compose down     # Stop services
```

## Kubernetes Production Deployment

```bash
# 1. Build and push Docker image
docker build -t orion-rag:latest .
docker push your-registry/orion-rag:latest

# 2. Configure Helm values
cp scalability/deployment/helm/values.yaml values.prod.yaml
# Edit values.prod.yaml with production settings

# 3. Deploy with Helm
helm install orion-rag scalability/deployment/helm/ \
  --values values.prod.yaml \
  --namespace orion-rag \
  --create-namespace

# 4. Verify deployment
kubectl get pods -n orion-rag
kubectl logs -f deployment/orion-rag-api -n orion-rag
```

## Environment Variables

See [.env.example](../.env.example) for all required environment variables.

### Critical Production Variables
| Variable | Description |
|---|---|
| `APP_SECRET_KEY` | 32-char random string for JWT signing |
| `DATABASE_URL` | PostgreSQL connection string |
| `REDIS_URL` | Redis connection string |
| `QDRANT_URL` | Qdrant cluster URL |
| `OPENAI_API_KEY` | Primary LLM provider key |

## Health Checks

```bash
curl http://localhost:8000/api/v1/health
# Expected: {"status": "healthy", "components": {...}}
```
