# CEASER Backend Docker Configuration

This directory contains production-ready Docker configuration for the CEASER FastAPI backend.

## Files

| File | Description |
|------|-------------|
| `Dockerfile` | Multi-stage production Dockerfile |
| `docker-compose.yml` | Local development configuration |
| `.dockerignore` | Excludes unnecessary files from image |

## Dockerfile Features

- **Multi-stage build**: Minimizes final image size
- **Python 3.12-slim**: Official slim base image
- **Non-root user**: Runs as `appuser` for security
- **Graceful shutdown**: Supports SIGTERM for clean termination
- **Health checks**: Built-in Docker health monitoring
- **SSE support**: `--timeout-keep-alive` for Server-Sent Events

## Environment Variables

Required environment variables (supply at runtime):

| Variable | Description | Example |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection | `postgresql://user:pass@host:5432/db` |
| `SUPABASE_URL` | Supabase project URL | `https://xxx.supabase.co` |
| `SUPABASE_ANON_KEY` | Supabase anon key | `eyJhb...` |
| `SUPABASE_SERVICE_ROLE_KEY` | Supabase service role key | `eyJhb...` |
| `JWT_SECRET` | JWT signing secret | Random string |
| `ENCRYPTION_MASTER_KEY` | Encryption key | Base64 encoded |
| `OPENAI_API_KEY` | OpenAI API key | `sk-...` |
| `GEMINI_API_KEY` | Gemini API key | `AIza...` |

Optional variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_AUTOMATION_WORKER` | `false` | Enable/disable background automation worker |
| `LLM_PROVIDER` | `bedrock` | Primary LLM provider |
| `BEDROCK_REGION` | `us-east-1` | AWS Bedrock region |

## Usage

### Build the image

```bash
docker build -t ceaser-backend:latest .
```

### Run with environment variables

```bash
docker run --rm -p 8000:8000 \
  -e DATABASE_URL=postgresql://user:pass@host:5432/db \
  -e SUPABASE_URL=https://xxx.supabase.co \
  -e SUPABASE_ANON_KEY=eyJhb... \
  -e SUPABASE_SERVICE_ROLE_KEY=eyJhb... \
  -e JWT_SECRET=secret \
  -e ENCRYPTION_MASTER_KEY=key \
  -e OPENAI_API_KEY=sk-... \
  -e ENABLE_AUTOMATION_WORKER=false \
  ceaser-backend:latest
```

### Verify endpoints

```bash
curl http://localhost:8000/health
curl http://localhost:8000/health/ready
```

## AWS ECS Fargate Deployment

### IAM Role for ECS Task

The ECS task should have an IAM role with:

- Bedrock access (for LLM)
- S3 access (for file uploads)
- Secrets Manager access (for database credentials)

### Container Definition

```json
{
  "name": "ceaser-backend",
  "image": "ACCOUNT.dkr.ecr.REGION.amazonaws.com/ceaser-backend:latest",
  "cpu": 512,
  "memory": 1024,
  "essential": true,
  "portMappings": [{
    "containerPort": 8000,
    "protocol": "tcp"
  }],
  "environment": [{
    "name": "ENABLE_AUTOMATION_WORKER",
    "value": "false"
  }],
  "logConfiguration": {
    "logDriver": "awslogs",
    "options": {
      "awslogs-group": "/ecs/ceaser-backend",
      "awslogs-region": "us-east-1",
      "awslogs-stream-prefix": "ecs"
    }
  }
}
```

## Security

- No secrets are baked into the image
- `.env` files are excluded from builds
- Container runs as non-root user
- Health checks verify application liveness

## Troubleshooting

### Container won't start

- Check that all required environment variables are set
- Verify database connectivity
- Check logs: `docker logs <container_id>`

### Health check fails

- Verify the container is listening on port 8000
- Check that `/health/live` endpoint responds

### Automation worker starts unexpectedly

- Ensure `ENABLE_AUTOMATION_WORKER=false` is set
- Check for duplicate environment variables
