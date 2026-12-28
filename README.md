# ERPAI AI service

The agent service behind the ERPAI Frappe app. It talks to an OpenAI-compatible model server (`AGENT_BASE_URL`) and holds no ERP database login: the site runs every tool itself.

    pip install -r requirements-api-core.txt -r requirements-api-features.txt
    AGENT_PROFILE=erp AGENT_BASE_URL=http://localhost:8000/v1 AGENT_API_TOKEN=change-me uvicorn api:app --port 8001
