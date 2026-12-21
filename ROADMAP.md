# LunaChat roadmap

LunaChat is a local-first assistant for conversations, tools and image generation. The next release should make existing chats recoverable and keep retries from duplicating messages or tool actions. Streaming comes next, once a turn can be interrupted safely.

## Current baseline · v0.2.1

These milestones are planning labels. The implementation below is in the workspace. Live release checks are still open.

| Area | Implemented | Still to verify |
| --- | --- | --- |
| Chat | Blank chats, history by user, global instructions, profiles, editing and regeneration | Desktop and mobile flows with a live model |
| Storage | SQLite metadata and JSON transcripts. The legacy migration snapshots the database, writes converted transcripts separately and leaves original files in place | Full restore including attachments and workflows on another installation |
| MCP access | Loopback by default, HTTPS and password for LAN, separate bearer token for client access to built-in tools | Real client connection, certificate trust and denied access from a second device |
| MCP permissions | Per-tool grants, one-time approvals for external calls, MCP image generation and local command discovery, plus rotating tool logs | Real HTTP and stdio servers, approval expiry, multiple tabs and disconnects |
| Images | ComfyUI workflows, manual generation, MCP requests and same-prompt regeneration | Live generation and recovery when ComfyUI goes offline |

See [MCP setup and permissions](MCP.md) for environment variables, approval behavior and log locations. The current design assumes one server process and a shared browser user. Browser sessions share the approval queue.

The offline baseline is seven tests in [test_assistant.py](test_assistant.py) and [test_mcp.py](test_mcp.py). Run `python -m unittest -v` in the project environment and `node --check static/app.js`. Use temporary data and simulated providers for automated tests.

## v0.2.2 · Recovery and reliable turns

### Sprint 1 · Prove recovery and verify MCP

| Order | Task | Acceptance check |
| --- | --- | --- |
| 1 | Establish version control, ignore private data and secrets, lock dependencies and document setup. Add lint and test commands. | A clean checkout starts with sample data and runs the offline suite. |
| 2 | Build backup and restore around SQLite, chat JSON, attachments, generated images, workflows and custom adapters. Pause writes while taking the snapshot. Inventory settings separately because they can contain credentials. | A manifest identifies missing or changed files. Restore to a different folder, remap paths and verify ownership, titles, messages, checksums and image links. |
| 3 | Add versioned migrations and atomic transcript writes. Detect mismatches between SQLite and files at startup. Document recovery from a failed upgrade. | A simulated interruption preserves the last complete transcript. Running the migration twice produces the same data. A failed restore leaves the working installation intact. |
| 4 | Exercise the existing MCP controls with a trusted test server, a harmless tool and a real client. Test the browser on desktop and mobile. | Check grant, approval, denial, expiry, revocation, restart and two tabs answering the same request. Only one approved action runs. Check that client credentials cannot authorize browser management and that logs omit arguments and secrets. |

**First deliverable.** Create a disposable fixture with two users, duplicate chat titles, a custom workflow and an image attachment. Use it for both a successful restore and a restore with a missing file.

### Sprint 2 · Keep one active turn per chat

- [ ] Give requests and messages stable IDs. Reserve a turn before saving the user message. Deduplicate repeated requests and return a busy response for a different overlapping send.
- [ ] Guard edits, deletion and regeneration with the same chat revision. Discard late results after a conflicting change. Keep other chats and read operations responsive.
- [ ] Persist interrupted and failed states. Retry the existing turn. If an external action may have completed, show the uncertainty and require a new decision before repeating it.
- [ ] Apply byte limits, image decoding and pixel limits to attachments. Validate workflow JSON before saving. Remove partial uploads on failure.
- [ ] Extend MCP diagnostics to model, image and storage operations. Link events by request ID and record duration and failure category without message text, credentials, tool arguments or images.

**Release check.** Hold a response open in chat A, send twice, then send in chat B. Restart while A is pending and retry it. B must finish independently. A must contain one user message and one final reply, with no repeated tool action.

## v0.3 · Streaming and conversation controls

- [ ] Extract model access from ChatManager.py. Support streaming where available and retain complete responses for other providers.
- [ ] Stream status, visible text, completion and errors to the UI. Show when a tool is waiting for approval. Keep private reasoning and partial tool arguments out of the visible reply.
- [ ] Add Stop, Retry and reconnect. Cancel pending approvals when a turn stops. Mark incomplete replies and exclude them from future prompts by default.
- [ ] Store alternate replies against stable message IDs. Let users branch from earlier messages without changing the original chat. Show context usage and support per-chat generation settings.

**Release check.** Compare time to first text and total response time on the same model and prompt. Test split Unicode, tool calls, switching chats mid-stream, cancellation during approval, provider timeout, reload and non-streaming fallback. A completed reply appears exactly once.

## v0.4 · Optional memory and context management

- [ ] Start with user-managed facts in SQLite. Keep memories private to a chat unless the user explicitly shares them across chats. Support inspect, edit, pin, delete and clear all.
- [ ] Budget context for instructions, the reply and recent turns before adding memories and summaries. Track source message IDs and keep summaries specific to each branch.
- [ ] Offer reviewable memory suggestions. Invalidate derived entries when their sources change or disappear. Evaluate retrieval quality before introducing embeddings.

**Release check.** Compare recall with memory on and off across two users and divergent branches. Verify deletion after restart, isolation between chats and adherence to the configured context limit.

## v0.5 · Background image generation

- [ ] Move ComfyUI work into a separate job queue keyed by chat and message ID. Track progress, cancellation, failure and retry. Preserve the distinction between direct user actions and MCP requests requiring approval.
- [ ] Add workflow presets, editable prompt previews and a gallery linked to source messages.

**Release check.** Keep chatting during a render, switch chats and restart with an unfinished job. Verify that images reach the correct message and that reconnecting does not submit a second render.

## v0.6 · Optional voice and reminders

- [ ] Add local text-to-speech, voice selection and playback controls.
- [ ] Add opt-in reminders with quiet hours, frequency limits and a global pause.

**Release check.** Disabled features perform no background generation or playback. Test reminders across restart and changes to local time.

## v1.0 · Windows installation and upgrades

- [ ] Provide a launcher and setup wizard with provider checks, optional dependency guidance and a sample conversation.
- [ ] Document installation, data locations, export, recovery and troubleshooting. Link to the MCP setup guide. Add update checks and rollback instructions.

**Release check.** On a clean Windows installation, test first launch, upgrade from a legacy fixture and rollback. Verify conversations, images, workflows, permissions and local-only defaults.

## Engineering practices

Keep FastAPI, SQLite and the existing frontend. Extract routes, storage, providers and UI modules as their behavior changes. Cover existing contracts before moving code. Keep the offline suite independent of live services and record live test results separately. Before adding server workers, replace in-process locks and the approval queue with shared coordination.
