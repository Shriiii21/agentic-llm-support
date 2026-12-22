# =============================================================================
#  Tier-1 Agentic Support Bot
# =============================================================================
#  A Streamlit chat app where a Groq-hosted LLM acts as an AGENT / ROUTER.
#
#  On every user message the LLM decides which of three tools to call:
#
#     1. search_knowledge_base  -> RAG over a local FAISS index (company FAQ)
#     2. get_ticket_status      -> mock "support ticket API" lookup
#     3. escalate_to_human      -> fallback for anger / human requests / off-topic
#
#  The reasoning model (Groq) and embedding model (local HuggingFace MiniLM)
#  are DECOUPLED. RAG retrieval runs locally and for free.
# =============================================================================


import os
import re

import streamlit as st
from dotenv import load_dotenv

# --- LangChain building blocks -----------------------------------------------
# Groq provides the hosted LLM.
from langchain_groq import ChatGroq

# LOCAL embeddings (free)
from langchain_huggingface import HuggingFaceEmbeddings

# in-memory vector store
from langchain_community.vectorstores import FAISS

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# NOTE: In LangChain 1.0+ the classic AgentExecutor + create_tool_calling_agent
# were moved out of langchain.agents into the langchain-classic package.
# We try the new (1.0) location first and fall back to the old location.
try:
    from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
except ImportError:
    from langchain.agents import create_tool_calling_agent, AgentExecutor


# -----------------------------------------------------------------------------
# 0. CONFIGURATION
# -----------------------------------------------------------------------------

# Load variables from .env
load_dotenv()

# Groq model
MODEL_NAME = "openai/gpt-oss-20b"

# The knowledge-base file that seeds the RAG tool.
# Sits next to this script.
DATA_FILE = os.path.join(
    os.path.dirname(__file__),
    "dummy_data.txt"
)

# A tiny local, free embedding model.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# =============================================================================
# 1. THE RAG RETRIEVER
# =============================================================================

@st.cache_resource(
    show_spinner="Indexing the knowledge base (first run downloads a small embedding model)..."
)
def get_retriever():
    """
    Load dummy_data.txt, chunk it, embed it locally,
    and return a retriever.
    """

    # (a) LOAD the raw text file
    documents = TextLoader(
        DATA_FILE,
        encoding="utf-8"
    ).load()

    # (b) SPLIT into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    # (c) EMBED locally + build FAISS vector index
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL
    )

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    # (d) Return top-3 most similar chunks
    return vector_store.as_retriever(
        search_kwargs={"k": 3}
    )


# =============================================================================
# 2. THE THREE TOOLS
# =============================================================================

@tool
def search_knowledge_base(query: str) -> str:
    """
    Look up official NimbusCloud product and policy information.

    USE THIS for any question about NimbusCloud itself:
    refunds and billing, password resets and login/2FA,
    API rate limits and error codes, pricing, plans,
    security/compliance, data retention, or support hours.

    This is the DEFAULT tool for informational "how / what / when"
    questions.

    The query should be the user's question rephrased for search.
    """

    retriever = get_retriever()

    docs = retriever.invoke(query)

    if not docs:
        return (
            "NO_RESULTS: The knowledge base contains nothing "
            "relevant to this query."
        )

    return "\n\n---\n\n".join(
        doc.page_content for doc in docs
    )


# -----------------------------------------------------------------------------
# Mock ticket database
# -----------------------------------------------------------------------------

_MOCK_TICKETS = {
    "1234": (
        "Status: IN PROGRESS. Assigned to the Tier-2 Networking team. "
        "Estimated resolution: 2 business days."
    ),
    "5678": (
        "Status: RESOLVED. Closed on 2026-08-18. "
        "You can reopen it within 14 days if the issue persists."
    ),
    "9012": (
        "Status: WAITING ON CUSTOMER. We replied on 2026-08-20 "
        "requesting your error logs."
    ),
}


@tool
def get_ticket_status(ticket_id: str) -> str:
    """
    Look up the live status of an EXISTING support ticket by its ID.

    USE THIS only when the user refers to a specific ticket,
    e.g. "#1234", "ticket 1234", or
    "what's the status of my case 5678".

    The ticket_id argument should be just the number/identifier
    the user mentioned.

    Do NOT use this for general product questions.
    Use search_knowledge_base for those.
    """

    # Remove everything except digits.
    digits = re.sub(r"\D", "", ticket_id)

    if digits in _MOCK_TICKETS:
        return f"Ticket #{digits}: {_MOCK_TICKETS[digits]}"

    return (
        f"No ticket was found with ID #{digits or ticket_id}. "
        "Please double-check the number, or I can connect you "
        "with a human agent."
    )


# -----------------------------------------------------------------------------
# Human escalation tool
# -----------------------------------------------------------------------------

@tool
def escalate_to_human(reason: str) -> str:
    """
    Hand the conversation off to a human support agent.

    USE THIS when:
      - the user is angry, frustrated, or upset;
      - the user explicitly asks for a human, agent, manager,
        or 'real person';
      - the request is clearly OUTSIDE NimbusCloud support scope;
      - the knowledge base has no answer and the user still needs help.

    The reason argument should briefly summarize why escalation is needed.
    """

    return (
        "ESCALATED. I've created a priority hand-off to our human "
        "support team "
        f"(reason: {reason}). A NimbusCloud specialist will reach "
        "out via your registered email shortly. "
        "Reference: CASE-ESC-4471."
    )


# =============================================================================
# 3. THE AGENT
# =============================================================================

@st.cache_resource(show_spinner="Starting the support agent...")
def get_agent_executor():
    """
    Wire the Groq LLM together with the three tools
    into a routing agent.
    """

    # -------------------------------------------------------------------------
    # (a) THE LLM
    # -------------------------------------------------------------------------

    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=4000,
    )

    # -------------------------------------------------------------------------
    # Tools
    # -------------------------------------------------------------------------

    tools = [
        search_knowledge_base,
        get_ticket_status,
        escalate_to_human
    ]

    # -------------------------------------------------------------------------
    # (b) SYSTEM PROMPT
    # -------------------------------------------------------------------------

    system_prompt = (
        "You are 'Nimbus', the Tier-1 automated support agent "
        "for NimbusCloud, a SaaS company. "
        "You are friendly, concise, and professional.\n\n"

        "You have NO built-in knowledge about NimbusCloud. "
        "You MUST use your tools to answer; never rely on your "
        "own assumptions about the company.\n\n"

        "ROUTING RULES:\n"

        "1. For any product, policy, billing, security, or how-to "
        "question (refunds, password resets, rate limits, pricing, "
        "etc.) call search_knowledge_base and answer ONLY from "
        "what it returns.\n"

        "2. If the user references a specific ticket number, "
        "call get_ticket_status.\n"

        "3. If the user is angry, asks for a human, or asks "
        "something outside NimbusCloud support, "
        "call escalate_to_human.\n\n"

        "ANTI-HALLUCINATION RULES:\n"

        "- If search_knowledge_base returns NO_RESULTS or lacks "
        "the answer, do NOT invent one. Say you don't have that "
        "information and offer to escalate to a human.\n"

        "- Never fabricate prices, dates, policies, or ticket statuses.\n"

        "- Keep answers short and grounded in the tool output."
    )

    # -------------------------------------------------------------------------
    # (c) PROMPT TEMPLATE
    # -------------------------------------------------------------------------

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),

        MessagesPlaceholder(
            "chat_history",
            optional=True
        ),

        ("human", "{input}"),

        MessagesPlaceholder(
            "agent_scratchpad"
        ),
    ])

    # -------------------------------------------------------------------------
    # (d) BUILD AGENT
    # -------------------------------------------------------------------------

    agent = create_tool_calling_agent(
        llm,
        tools,
        prompt
    )

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
        return_intermediate_steps=True,
    )


# =============================================================================
# 4. STREAMLIT CHAT INTERFACE
# =============================================================================

st.set_page_config(
    page_title="Tier-1 Agentic Support Bot",
    page_icon="🤖"
)

st.title("🤖 Tier-1 Agentic Support Bot")

st.caption(
    f"LLM router: Groq · {MODEL_NAME}  |  "
    "RAG: local FAISS + MiniLM embeddings"
)


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------

with st.sidebar:

    st.header("How it works")

    st.markdown(
        "On every message the LLM **decides which tool to call**:\n\n"
        "- 📚 **Knowledge Base** — product & policy questions "
        "(RAG over the FAQ)\n"
        "- 🎫 **Ticket API** — status of a ticket like `#1234`\n"
        "- 🙋 **Escalation** — anger, 'talk to a human', or off-topic"
    )

    st.divider()

    st.subheader("Try these")

    st.markdown(
        "- *What is your refund policy?* → Knowledge Base\n"
        "- *How do I reset my password?* → Knowledge Base\n"
        "- *What's the status of ticket #1234?* → Ticket API\n"
        "- *This is useless, get me a human!* → Escalation"
    )


# =============================================================================
# API KEY CHECK
# =============================================================================

if not os.getenv("GROQ_API_KEY"):

    st.error(
        "**GROQ_API_KEY is not set.** "
        "Add your Groq API key to `.env` and restart the app."
    )

    st.stop()


# =============================================================================
# CONVERSATION HISTORY
# =============================================================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm the NimbusCloud support bot. "
                "Ask me about refunds, password resets, "
                "rate limits, or a ticket status."
            )
        }
    ]


# -----------------------------------------------------------------------------
# Re-draw conversation
# -----------------------------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )


# =============================================================================
# HANDLE NEW USER MESSAGE
# =============================================================================

if user_input := st.chat_input("Type your question..."):

    # -------------------------------------------------------------------------
    # 1. Store + show user message
    # -------------------------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):

        st.markdown(user_input)


    # -------------------------------------------------------------------------
    # 2. Convert previous turns into LangChain messages
    # -------------------------------------------------------------------------

    chat_history = []

    for msg in st.session_state.messages[:-1]:

        if msg["role"] == "user":

            chat_history.append(
                HumanMessage(
                    content=msg["content"]
                )
            )

        else:

            chat_history.append(
                AIMessage(
                    content=msg["content"]
                )
            )


    # -------------------------------------------------------------------------
    # 3. Run the agent
    # -------------------------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            executor = get_agent_executor()

            result = executor.invoke(
                {
                    "input": user_input,
                    "chat_history": chat_history
                }
            )

            answer = result["output"]

            st.markdown(answer)


            # -----------------------------------------------------------------
            # Show tools used
            # -----------------------------------------------------------------

            steps = result.get(
                "intermediate_steps",
                []
            )

            if steps:

                used = ", ".join(
                    action.tool
                    for action, _obs in steps
                )

                with st.expander(
                    f"🔧 Tools used: {used}"
                ):

                    for action, observation in steps:

                        st.markdown(
                            f"**{action.tool}** — "
                            f"input: `{action.tool_input}`"
                        )

                        st.code(
                            str(observation),
                            language="text"
                        )


    # -------------------------------------------------------------------------
    # 4. Persist assistant answer
    # -------------------------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )