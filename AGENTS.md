# Project Memory & Learning Guidelines (`d:\Agentic`)

## Project Overview
- **Project:** HireLens AI (`hirelens-ai`) — AI Hiring-Panel & GitHub Cross-Verifier
- **Framework:** LangGraph (`StateGraph`) + Pydantic v2 + PyMuPDF + httpx + Streamlit
- **Runtime:** Windows, Python 3.13 (`venv` + `pip`)

## LLM Provider Configuration (Locked Choice)
- **Primary (Default):** Google AI Studio (Gemini Flash) via `langchain-google-genai`.
- **Backup Cloud Mode:** Single model factory in `src/config.py` allowing seamless switching via `.env` (`LLM_PROVIDER=gemini|groq`) to `groq` (for ultra-fast open-weight cloud inference).

## Mandatory Teaching & Explanation Rule
- **Learning-First Mode (Always Active):** The user is building this project **to learn**.
- For **every step, file, concept, and command**:
  1. Explain **what** is being built and **why** that design decision was made (not just dumping code).
  2. Break down new concepts (e.g., LangGraph `StateGraph`, Pydantic validation, factory pattern, structured outputs, conditional edges) clearly in plain English.
  3. Explain how data flows into and out of each component.
  4. Walk step-by-step and wait for the user's confirmation or questions before jumping ahead through multiple phases at once.
  5. **Manual Verification Checklist:** After every step, always give the user concrete commands or checks they can run themselves to manually inspect and verify the previous step's progress.
