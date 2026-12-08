# freehand-local

Freehand is a coding agent CLI for Linux and macOS. This package bundles the Python application and uses uv to
run it. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

Install the package with `uv` on your PATH and Ollama running with at least one model installed.
[Install Ollama](https://ollama.com/)

```sh
npm install -g freehand-local
cd your/project
freehand
```

Choose an installed model on the first run. Freehand remembers it for new sessions. Use `/model` to switch or
`freehand models` to list models from the terminal.
