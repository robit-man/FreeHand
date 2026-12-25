# Freehand Local

<p align="center">
  <img src="https://cdn.jsdelivr.net/npm/freehand-local@0.1.37/freehand-local-header.svg" width="690"
       alt="Freehand Local. DONT TREAD ON ME OR MY MODELS.">
</p>

Freehand Local is a coding agent for Linux and macOS. The npm install prepares Python 3.12 and its dependencies.
Freehand can then start offline, including its first launch. Keep npm lifecycle scripts enabled when installing.

Install with Node.js 18 or later and npm. For the default Ollama provider, start Ollama with a model installed.
[Install Ollama](https://ollama.com/)

```sh
npm install -g freehand-local
cd your/project
freehand
```

Choose an installed model on the first run. Freehand remembers it for new sessions. Use `/model` to switch or
`freehand models` to list models from the terminal. A running Qwen4 Hyperdrive installation is detected and
registered automatically; `freehand login hyperdrive` makes it the default connection.

The terminal can show a compact color ASCII preview when the model opens an inline image.

Inside a session, run `/login openrouter`, `/login anthropic`, `/login openai`, `/login ollama` or another supported
service to sign in and switch the current conversation. Saved credentials can be reused.

## Local model acceleration

Freehand can run local Ollama GGUF models directly in llama.cpp on Linux with CUDA. Pick your existing model
with `/model`. Freehand discovers a compatible llama-server, including one installed with Ollama, and checks
system RAM and GPU memory before starting a coding turn. It counts shared GPU memory once, reserves space for
vision projectors, and tries a smaller context if startup fails. The terminal reports the context the live
server allocated.

On hosts with a broker, Freehand uses its GPU leases. On other supported hosts, it launches a temporary loopback
server with n-gram speculative decoding. If acceleration is unavailable, Freehand uses regular Ollama.
Set `FREEHAND_LOCAL_INFERENCE=ollama` to select regular Ollama explicitly. The broker is part of
[robit-man/ollama-unify](https://github.com/robit-man/ollama-unify).
[Local acceleration settings](https://github.com/robit-man/FreeHand/blob/main/docs/config.md#local-inference-acceleration)

## Browser and saved history

Run `freehand web` to open Freehand Local in your browser. Use **Ctrl/Cmd+F → Search saved history** in a conversation
to find data in compacted turns and full command output. From the terminal, use
`freehand sessions search SESSION_ID "search text"`.

## Connect your workflow

Run `/telegram` to pair a Telegram bot with your active session, stream model thinking and tool output, and send
prompts or commands from your phone. [Telegram setup](https://github.com/robit-man/FreeHand/blob/main/docs/usage.md#telegram)

The package includes the on-demand `local-browser` skill. Configure it with `freehand mcp browser` to use
installed Playwright for browser control and site search. Add a keyed MCP endpoint from the Freehand prompt box
with `/mcp add {"name":"docs","url":"https://docs.example/mcp","key":"your-key"}`.
[Browser and MCP setup](https://github.com/robit-man/FreeHand/blob/main/docs/usage.md#mcp-servers)

The package bundles the [Neural Commits adapter](https://github.com/robit-man/neural-commits-bridge).
Start Freehand normally and use `/memory` or `freehand memory status` to see the local catalog.
`freehand memory read lab/voltage` reads an approved claim by scope, and
`freehand memory propose -` stages claim JSON for independent review through `/memory approve`.

Registered local workflow providers receive a project scope on inference requests. Both terminal and headless
sessions emit the scope with their turn-completion hook so a workflow verifier can check the result.
[Workflow registration](https://github.com/robit-man/FreeHand/blob/main/docs/config.md#commands-trust-and-hooks)


## Neural Commits behavior transfer

Use `freehand memory transfer` or the **Neural Commits** web drawer to
inspect captured decisions, qualification results, and runtime-confirmed applications.
Freehand records run references locally for all configured providers and discovers a compatible
standalone engine for the selected local model. The engine owns independent qualification and applies
eligible approved revisions automatically. Install and configure the native engine separately.
[Freehand usage guide](https://github.com/robit-man/FreeHand/blob/main/docs/usage.md#native-behavior-transfer)
