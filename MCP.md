# LunaChat MCP setup

LunaChat listens on 127.0.0.1:8000 by default. Built-in tools work inside chat without a client token. Set the environment variables below before starting App.py. Restart after changes.

## Connect an MCP client

Set LUNACHAT_MCP_TOKEN to a long random value in the server environment. Configure the client to POST JSON-RPC to http://127.0.0.1:8000/mcp with the header `Authorization: Bearer <token>`. Both GET and POST return 503 when no token is configured and 401 for incorrect credentials. Keep the token out of URLs, chat messages and source files.

The endpoint exposes only enabled built-in tools. An authenticated client can list tools and call math or web search when enabled. Web searches send queries to the configured provider. An image request also requires approval in LunaChat. Give the client enough time for approval and generation.

## Manage external tools

1. Open Settings → MCP. Add a trusted HTTP URL or import a trusted JSON configuration up to 1 MiB. HTTP discovery contacts the address immediately. For local stdio commands, choose Refresh and review the process launch first.
2. Select the tools you want under **Available to chat**. Existing installations start with external grants empty. The same tool name can only be granted on one server. Recheck grants after a server change or rediscovery.
3. Keep a LunaChat tab visible. Review the source, server, action and arguments before choosing **Allow once**. Denial, closing the dialog with Escape or waiting 90 seconds cancels the request. Four simultaneous requests can wait. Disabling a server or revoking a grant blocks pending calls at dispatch. It cannot stop a process already running.

Approvals apply to all external calls and MCP image generation. Manual image generation from the composer remains a direct user action. Local processes run under your OS account. Only use trusted configurations. Protect Data/config.json because it stores external server credentials. The approval dialog may display sensitive tool arguments. All browser sessions share the same user and approval queue.

## Optional LAN mode

Use a TLS certificate valid for the LAN hostname or IP that your devices trust. Keep its private key outside the project. Set these variables in the server environment.

| Variable | Value |
| --- | --- |
| LUNACHAT_HOST | The computer's LAN IP to listen on |
| LUNACHAT_PASSWORD | A strong browser password, different from the MCP token |
| LUNACHAT_CERT | Path to the PEM certificate chain |
| LUNACHAT_KEY | Path to its PEM private key |

Start App.py and open https://your-lan-host:8000 using the name on the certificate. Sign in as **luna**. This password also protects local browser sessions when set. Use the HTTPS URL ending in /mcp and the separate bearer token for LAN clients. Use one process and restrict network access to trusted devices. With default local settings, other local processes can use the management API. Set a browser password for shared machines.

## Diagnostics

Data/mcp.log records tool request IDs, elapsed milliseconds and outcome categories. It rotates at 512,000 bytes with three backups. Approval details and tool arguments are excluded from this log. Chat transcripts can still contain tool inputs and results. Run `python -m unittest -v` in the project environment for offline checks.
