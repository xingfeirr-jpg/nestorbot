# nestorbot

A lightweight personal AI assistant with long-term memory.

## What is nestorbot?

nestorbot is a personal AI assistant that can chat with you through Telegram, CLI, or Web interface. Unlike regular chatbots, nestorbot has a built-in memory system called **xMemory** that learns from your conversations over time, enabling it to provide personalized and context-aware responses.

## Features

- **Multi-Platform Support** - Chat via Telegram bot, command line, or web browser
- **Tool-Augmented Agent** - Can read/write files and execute shell commands when needed
- **Long-term Memory (xMemory)** - Stores and organizes your conversation history in a knowledge graph
- **LLM Agnostic** - Works with OpenAI, Anthropic, Ollama, and 100+ other LLM providers via LiteLLM

## Prerequisites

- Python 3.11 or higher
- Neo4j Database (required for xMemory)
- LLM API keys (OpenAI, Anthropic, etc.)

## Installation

```bash
git clone https://github.com/stalwarthuang/nestorbot.git
cd nestorbot
pip install -e .
```

## Configuration

Create a `.env` file in the project root:

```bash
# LLM API Keys (at least one required)
OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...

# Neo4j Database (required)
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password

# Telegram (optional, for Telegram bot mode)
# TELEGRAM_BOT_TOKEN=your_bot_token
# TELEGRAM_ALLOWED_USERS=your_user_id
```

### Setting up Neo4j

1. Install [Neo4j Desktop](https://neo4j.com/download/) or use Neo4j Aura cloud
2. Create a new database
3. Copy the connection details to your `.env` file

## How to Run

### CLI Mode

Interactive chat in your terminal:

```bash
nestorbot agent
```

### Telegram Bot Mode

Start the Telegram bot:

```bash
nestorbot gateway
```

Before using Telegram, create a bot via [@BotFather](https://t.me/BotFather) and get your user ID from [@userinfobot](https://t.me/userinfobot).

### Web Interface

Start the web server:

```bash
nestorbot web
```

Then open http://localhost:8000 in your browser.

## Project Structure

```
nestorbot/
├── agent/           # Core agent logic, tools, and context building
├── channels/        # Telegram bot integration
├── cli/             # Command-line interface commands
├── config/          # Configuration schemas and loading
├── providers/       # LLM provider integrations
├── session/         # Conversation history management
├── web/             # Web interface (FastAPI)
├── xmemory/         # Long-term memory system
│   ├── manager.py   # Memory pipeline (boundary detection, episode generation, etc.)
│   ├── graph_store.py # Neo4j graph operations
│   └── retriever.py  # Memory retrieval
└── utils/           # Helper functions
```

## Dependencies

| Package | Purpose |
|---------|---------|
| litellm | LLM integration (100+ models) |
| neo4j | Knowledge graph storage |
| python-telegram-bot | Telegram bot |
| fastapi, uvicorn | Web interface |
| typer, rich | CLI interface |
| numpy, scikit-learn | Memory optimization |

## License

MIT License
