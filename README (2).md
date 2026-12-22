# 🤖 Tier-1 Agentic Support Bot

An **agentic AI support assistant** that uses an LLM as a **router**: on every
message the model decides — on its own — which of three tools to call. Built
with **LangChain**, **OpenRouter** (a free, tool-capable model — Z.ai GLM 5.2 by default), **FAISS**, and **Streamlit**.

This project demonstrates the core pattern behind modern AI support products:
instead of hard-coded `if/else` intent rules, you describe a set of tools and
let the LLM route to the right one.

---

## ✨ What it does

The bot answers customer questions for a fictional SaaS company (**NimbusCloud**)
by dynamically choosing between three tools:

| Tool | When the agent picks it | Backed by |
|------|-------------------------|-----------|
| 📚 **Knowledge Base (RAG)** | Product / policy / how-to questions (refunds, password resets, rate limits, pricing) | FAISS vector search over `dummy_data.txt` |
| 🎫 **Ticket API** | User references a ticket, e.g. `#1234` | Mock Python function (stands in for Zendesk/Jira) |
| 🙋 **Escalation** | User is angry, asks for a human, or is off-topic | Fallback hand-off function |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U["👤 User"] -->|types a message| UI["Streamlit Chat UI<br/>(app.py)"]
    UI -->|input + chat history| AG{"🧠 LLM Agent / Router<br/>OpenRouter · GLM 5.2 (free)<br/>temperature = 0"}

    AG -->|product / policy question| T1["📚 search_knowledge_base"]
    AG -->|ticket number e.g. #1234| T2["🎫 get_ticket_status"]
    AG -->|anger / human / off-topic| T3["🙋 escalate_to_human"]

    T1 --> VS[("FAISS vector store")]
    VS --> EMB["Local MiniLM embeddings<br/>(HuggingFace, free/offline)"]
    EMB --> KB["dummy_data.txt<br/>(company FAQ)"]

    T1 -->|retrieved context| AG
    T2 -->|ticket status| AG
    T3 -->|escalation confirmed| AG

    AG -->|grounded final answer| UI --> U
```

**The key idea:** the arrows out of the agent are *chosen by the LLM at
runtime*, not by code we wrote. That is what makes this **agentic**.

**A deliberate design decision:** the reasoning model (OpenRouter, hosted) and
the embedding model (MiniLM, local) are **decoupled**. OpenRouter is an
inference-only gateway with no embeddings endpoint, so RAG retrieval runs
locally and for free/offline, while the "brain" uses hosted inference you can
point at any model — including free ones.

---

## 🚀 Quick start

```bash
# 1. Install dependencies (first run also downloads a ~80 MB embedding model)
pip install -r requirements.txt

# 2. Add your OpenRouter API key
cp .env.example .env          # then edit .env and paste your key
# Get a free key at: https://openrouter.ai/keys

# 3. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

> **Note:** the FAISS index is built in-memory from `dummy_data.txt` on startup,
> so there's no separate ingestion step — just run and chat.

---

## 🧪 Demo prompts (one per tool)

| Say this… | …and the agent routes to |
|-----------|--------------------------|
| "What is your refund policy?" | 📚 Knowledge Base |
| "How do I reset my password?" | 📚 Knowledge Base |
| "What's the status of ticket #1234?" | 🎫 Ticket API |
| "This is useless, get me a human!" | 🙋 Escalation |
| "What's the capital of France?" | 🙋 Escalation (out of scope) |

Each answer includes a **"🔧 Tools used"** expander so you can *prove* which
tool fired — handy for a live demo.

---

## 🛡️ How hallucination is mitigated

This matters for support bots, so it's built in at three layers:

1. **`temperature=0`** — the model is as deterministic and factual as possible.
2. **Grounded answers** — the system prompt tells the model it has *no built-in
   knowledge* of NimbusCloud and must answer **only** from what
   `search_knowledge_base` returns.
3. **Honest "I don't know"** — if retrieval returns `NO_RESULTS`, the agent is
   instructed to admit it and offer escalation instead of inventing an answer.
   The ticket tool likewise returns an explicit "not found" rather than a fake
   status.

---

## 🗂️ Project structure

```
rag_project/
├── app.py             # Streamlit app: RAG setup, 3 tools, agent, chat UI (heavily commented)
├── dummy_data.txt     # Fake SaaS FAQ that seeds the RAG knowledge base
├── requirements.txt   # Python dependencies
├── .env.example       # Template for OPENROUTER_API_KEY (copy to .env)
├── .gitignore         # Keeps .env and caches out of version control
└── README.md          # You are here
```

---

## 🎤 Interview talking points

**"Walk me through the architecture."**
A Streamlit front-end sends each message to a LangChain `AgentExecutor`. The
agent is an OpenRouter-hosted LLM (a free, tool-capable model — GLM 5.2 by
default) bound to three tools via `create_tool_calling_agent`. Because OpenRouter is
OpenAI-compatible, we talk to it with the standard `ChatOpenAI` client pointed
at OpenRouter's base URL. The LLM reads each tool's name, docstring, and
argument schema, then emits a structured tool call. The executor runs that
tool, feeds the result back to the model, and loops until the model returns a
final answer.

**"Why is this 'agentic' and not just a chatbot?"**
There is no hand-written intent classifier or `if "refund" in msg` branching.
The routing decision is made by the LLM at runtime based on the tool
descriptions. Adding a fourth capability is just adding a fourth `@tool`
function — no routing code changes.

**"How does the agent know which tool to use?"**
Almost entirely from the **tool docstrings** plus the system prompt. That's why
the docstrings in `app.py` are written like routing instructions ("USE THIS
for…"). Vague docstrings are the number-one cause of bad routing.

**"How does RAG work here?"**
`dummy_data.txt` is split into ~500-char overlapping chunks, each embedded
locally with MiniLM and stored in a FAISS index. At query time we embed the
question and pull the top-3 most semantically similar chunks, which the LLM uses
as grounded context.

**"Why local embeddings instead of the LLM provider's?"**
OpenRouter is an inference-only gateway — no embeddings API. Decoupling lets the
retrieval layer run free/offline while the reasoning layer stays hosted. It also
means you can swap the model (or provider) without touching the RAG layer — the
payoff of routing through an OpenAI-compatible endpoint.

**"How do you stop it from making things up?"**
`temperature=0`, a system prompt that forbids relying on built-in knowledge,
grounding answers strictly in retrieved text, and explicit `NO_RESULTS` /
"ticket not found" signals that trigger an honest "I don't know" + escalation.

**"How would you take this to production?"**
Swap the mock ticket function for a real Zendesk/Jira API call (the agent
interface is unchanged), persist the FAISS index to disk (or move to a managed
vector DB), add auth + conversation logging, stream responses, and add
evaluation/guardrails on tool selection.

---

## 🔧 Tech stack & why

- **Streamlit** — fastest way to a clean, shareable chat UI in pure Python.
- **LangChain** — provides the tool-calling agent runtime (`AgentExecutor`).
- **OpenRouter (free models)** — one OpenAI-compatible endpoint that routes to
  many models, including free ones with tool calling (default: Z.ai GLM 5.2).
  The model ID is set via the `OPENROUTER_MODEL` env var, so it's swappable in
  one line as the free lineup changes.
- **FAISS** — in-memory vector store; single dependency, nothing to host.
- **HuggingFace MiniLM** — tiny, free, offline embedding model for RAG.

---

## 🩺 Troubleshooting

**A flood of `ModuleNotFoundError: No module named 'torchvision'` in the console.**
Harmless noise, not a crash — the app still runs. Streamlit's dev file-watcher
crawls every imported module's source; `transformers` (pulled in by our local
embeddings) lazily loads optional *image* models that need `torchvision`, which
we don't install (we only do text embeddings). It's silenced by
`.streamlit/config.toml` (`fileWatcherType = "none"`), included in this repo.

**`DeprecationWarning: langchain-community is being sunset`.**
Advisory only — `FAISS` and `TextLoader` still work. In LangChain 1.0 these
community integrations are gradually moving to standalone packages; migrate when
convenient.

**`ImportError: cannot import name 'create_tool_calling_agent'`.**
LangChain 1.0 moved the classic agent constructors into the `langchain-classic`
package (listed in `requirements.txt`). `app.py` imports them from
`langchain_classic.agents` with a fallback to the old `langchain.agents`
location, so it runs on both LangChain 1.0.x and 0.3.x.

---

*Built as a portfolio project to demonstrate agentic AI and LLM tool routing.*
