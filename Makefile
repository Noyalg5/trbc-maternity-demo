.PHONY: up down data train serve chatbot dashboard test demo demo-clean

up: ## Start MySQL 8 (via Docker Compose) and wait for healthy
	docker compose --env-file .env -f infra/docker-compose.yml up -d
	@echo "Waiting for MySQL to report healthy..."
	@for i in $$(seq 1 30); do \
		status=$$(docker inspect --format='{{.State.Health.Status}}' trbc-mysql 2>/dev/null || echo starting); \
		if [ "$$status" = "healthy" ]; then echo "MySQL is healthy."; break; fi; \
		if [ "$$i" = "30" ]; then echo "ERROR: MySQL never became healthy after ~90s." >&2; exit 1; fi; \
		sleep 3; \
	done
	docker compose --env-file .env -f infra/docker-compose.yml ps

down: ## Stop and remove containers
	docker compose --env-file .env -f infra/docker-compose.yml down

data: ## Generate/refresh data via the configured DataSource backend
	uv run python -m pipeline.build_dataset

train: ## Train the model, then verify it against tests/test_model.py
	uv run python -m model.train
	uv run pytest tests/test_model.py

serve: ## Run the FastAPI prediction service (host/port from config.yaml)
	uv run python -m service.main

chatbot: ## Run the multilingual chatbot
	uv run streamlit run chatbot/app.py

dashboard: ## Run the Streamlit dashboard (host/port from config.yaml)
	uv run streamlit run dashboard/app.py \
		--server.address $$(uv run python -c "from pipeline.config import load_config; print(load_config()['dashboard']['host'])") \
		--server.port $$(uv run python -c "from pipeline.config import load_config; print(load_config()['dashboard']['port'])")

test: ## Run the test suite
	uv run pytest

demo: ## Full live demo from a clean state: up, data, train, serve, PHP client, artifact paths (see docs/DEMO.md)
	@bash scripts/demo.sh

demo-clean: ## Tear down the demo: stop background /service, stop MySQL, remove generated artifacts
	@bash scripts/demo_clean.sh
