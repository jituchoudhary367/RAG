# Operations Runbook

## Incident Response Playbook

### High Latency (P95 > 3s)
1. Check Grafana dashboard for bottleneck: `make docker-up && open http://localhost:3000`
2. Inspect Langfuse trace for slowest step
3. Check Redis cache hit rate — low rate means cold queries are expensive
4. Check Qdrant collection health: `curl http://localhost:6333/collections`
5. Scale FastAPI workers: increase `--workers` in uvicorn config

### High Hallucination Rate (> 3%)
1. Lower `CONFIDENCE_THRESHOLD` to force more refusals
2. Inspect Langfuse traces for low-scoring retrievals
3. Re-run evaluation: `make evaluate`
4. Check if documents are stale — re-ingest: `make ingest`

### Retrieval Quality Drop (Recall@K < 85%)
1. Check if new documents were added without re-indexing
2. Run `make index` to rebuild the vector index
3. Verify embedding model is unchanged in `.env`
4. Run `make evaluate` and check `evaluation/reports/`

### Cache Invalidation
```bash
# Clear all Redis caches
redis-cli FLUSHDB

# Or selectively clear by key prefix
redis-cli --scan --pattern "retrieval:*" | xargs redis-cli DEL
redis-cli --scan --pattern "embedding:*" | xargs redis-cli DEL
redis-cli --scan --pattern "response:*" | xargs redis-cli DEL
```

### Database Maintenance
```bash
# Run migrations
make migrate

# Backup PostgreSQL
pg_dump $DATABASE_URL > backup_$(date +%Y%m%d).sql

# Inspect memory tables
psql $DATABASE_URL -c "SELECT COUNT(*) FROM user_sessions;"
```

## Monitoring Checklist (Daily)

- [ ] Check `Avg Latency` in Grafana — target < 1s
- [ ] Review `Hallucination Rate` — target < 2%
- [ ] Verify `Retrieval Recall@K` — target > 90%
- [ ] Check `Cost/Day` — alert if > 20% above baseline
- [ ] Inspect `Failure Rate` — target < 1%
- [ ] Verify Redis memory usage — alert if > 80%
- [ ] Check Qdrant disk usage — alert if > 70%

## Useful Commands

```bash
# View API logs
docker-compose logs -f api

# Restart specific service
docker-compose restart redis

# Check Qdrant collections
curl http://localhost:6333/collections | python -m json.tool

# Check Kafka topics
docker-compose exec kafka kafka-topics.sh --list --bootstrap-server localhost:9092
```
