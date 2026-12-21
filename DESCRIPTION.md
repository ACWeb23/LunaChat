# LunaChat

LunaChat is a local-first AI assistant that runs in your browser and connects to a language model server you choose. You can keep conversations on your computer, use tools during a chat, and generate images through ComfyUI.

LunaChat provides the chat interface and coordinates requests between services. You run the model separately, so you can switch models or providers while keeping your conversation history.

## What you can do

- **Chat with a local model.** Connect to KoboldCpp, llama.cpp or an OpenAI-compatible server. Choose a prompt adapter for raw completions and customize the assistant’s instructions.
- **Revisit conversations.** Open previous chats, edit messages, regenerate replies and attach images for models that support visual input.
- **Use tools in chat.** Run calculations, search the web or connect external tools through the Model Context Protocol (MCP). Choose which external tools the assistant can use and review each call before it runs.
- **Generate images.** Select a ComfyUI workflow, illustrate a scene from the conversation or reuse a saved prompt to generate another image.

## Getting started on Windows

Start your model server, then run these commands in PowerShell from the LunaChat project folder.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe App.py
```

Open [LunaChat](http://127.0.0.1:8000) and use **Settings** to check the model connection. The default model server address is `http://127.0.0.1:5001`. If you want image generation, start ComfyUI separately. Its default address is `http://127.0.0.1:8188`.

## How it works

A Python backend built with FastAPI serves the HTML, CSS and JavaScript interface. SQLite stores chat metadata, while JSON files hold the messages. Model adapters and image workflows are separate files so you can customize them independently.

| Folder | Contents |
| --- | --- |
| `Data/` | SQLite database, settings and diagnostic logs |
| `Data/Chats/` | Conversation transcripts |
| `Data/GeneratedImages/` | Generated images and chat attachments |
| `Adapters/` | Model-specific prompt formats |
| `Workflows/` | ComfyUI workflow definitions |

## Privacy and access

LunaChat listens on the local computer by default. Requests go to the services you configure. Web searches send queries to a search provider, and external tools receive the arguments you approve. Treat the `Data/` folder as private because it can contain conversations, images and service credentials.

For LAN access, client authentication and tool permissions, see the [MCP setup guide](MCP.md). The [project roadmap](ROADMAP.md) tracks current capabilities, outstanding checks and planned releases.
