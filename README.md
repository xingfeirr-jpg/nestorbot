<div align="center">
  <img 
    src="assets/nestorbot_logo.png"
    alt="nestorbot"
    width="550">
  <h1>nestorbot: Personal AI Assistant</h1>
</div>

🐧 nestorbot is an personal AI Agent assistant inspired by nanobot(https://github.com/HKUDS/nanobot).

## Key Features of nestorbot


## Architecture
<img src="assets/agent_arch.png" alt="nestorbot architecture">

## Projcet Structure
```
nestorbot/
├── nestorbot/                  # Main package
│   ├── __init__.py             # Package entry, version info
│   ├── __main__.py             # CLI entry point
│   ├── agent/                  # Agent core logic
│   │   ├── agent_loop.py       # Main agent processing loop
│   │   ├── context.py          # Context & prompt builder
│   │   ├── memory.py           # Memory management (daily/long-term)
│   │   ├── skills.py           # Skills loader
│   │   └── tools/              # Agent tools
│   │       ├── base.py         # Tool base class
│   │       ├── registry.py     # Tool registry
│   │       ├── fs_tools.py     # File system tools (read/write/edit)
│   │       └── shell.py        # Shell command execution
│   ├── channels/               # Chat channel integrations
│   │   ├── base.py             # Channel base class
│   │   ├── manager.py          # Channel manager
│   │   └── telegram.py         # Telegram bot implementation
│   ├── cli/                    # Command line interface
│   │   └── command.py          # CLI commands (onboard, gateway, agent)
│   ├── config/                 # Configuration management
│   │   ├── loader.py           # Config file loader
│   │   └── schema.py           # Pydantic config schemas
│   ├── msgbus/                 # Message bus for async communication
│   │   ├── events.py           # Message event types
│   │   └── queue.py            # Async message queue
│   ├── providers/              # LLM provider integrations
│   │   ├── base.py             # Provider base class
│   │   └── llm_provider.py     # LiteLLM provider implementation
│   ├── session/                # Session management
│   │   └── manager.py          # Conversation history manager
│   ├── skills/                 # Built-in skills (markdown instructions)
│   ├── rag/                    # RAG module (TODO)
│   └── utils/                  # Utility functions
│       └── util.py             # Helper functions
├── assets/                     # Images and logos
├── docs/                       # Documentation
├── test/                       # Test files
├── workspace/                  # Default workspace (gitignored)
├── pyproject.toml              # Project config & dependencies
├── README.md                   # This file
└── SECURITY.md                 # Security guidelines
```

## Quick Start

## Chat App
Chat to your nestorbot through Telegram anytime

| Channel | Setup |
|---------|-------|
| **Telegram** | Token |

<details>
<summary><b style="color: green">Telegram</b></summary>

#### 1. Create a new bot and get your id
- Open Telegram and search `@BotFather`

  <img src="assets/botfather.png" alt="Telegram @BotFather" width="500">
- Send `/newbot` to create a new bot for your nestorbot, then follow prompts
- Then BotFather will send the token, copy the token
- Get your user ID from `@userinfobot` on Telegram.

  <img src="assets/userinfobot.png" alt="Telegram @userinfobot" width="500">

#### 2. Configure

```json
{
  "channels": {
    "telegram": {
      "enabled": true,
      "token": "YOUR_BOT_TOKEN",
      "allowFrom": ["YOUR_USER_ID"]
    }
  }
}
```

**3. Run**

```bash
nanobot gateway
```

</details>

## License

This project is licensed under the MIT License.

## Acknowledgements

This project is based on nanobot (MIT License). Original copyright © 2025 nanobot contributors.
