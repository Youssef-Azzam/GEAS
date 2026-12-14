# Docker Deployment

## Low-RAM local demo

```powershell
docker compose --env-file .env.local.generated -f docker-compose.advisory.yml -f docker-compose.local-data.yml up -d postgres redis advisory-api final-twin-support evside-api dashboard
```

The OPF fallback worker is intentionally omitted from the default command.

## Stop services

```powershell
docker compose -f docker-compose.advisory.yml -f docker-compose.local-data.yml down
```

## Validate config without starting containers

```powershell
docker compose --env-file .env.local.generated -f docker-compose.advisory.yml -f docker-compose.local-data.yml config --quiet
```

For a fresh clone, restore data/model artifacts first.
