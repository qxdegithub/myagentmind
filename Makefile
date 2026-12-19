.PHONY: install dev test docker-up docker-down

install:
	cd server && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
	cd frontend && npm install

dev:
	$(MAKE) -j2 frontend-dev server-dev

frontend-dev:
	cd frontend && npm run dev

server-dev:
	cd server && .venv/bin/uvicorn app.main:app --reload --port 8000

test:
	cd server && AI_DEMO_MODE=true DATA_DIR=./.test-data .venv/bin/pytest -q
	cd frontend && npm run build

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
