# Overview

Python demos focussed on AI

Learning from YouTube videos and using HuggingFace.com

## Setup

This repository uses [uv](https://docs.astral.sh/uv/) to manage Python and
dependencies. Install uv, then create the local environment from the committed
lockfile:

```sh
uv sync
```

Run scripts through uv so they always use that environment:

```sh
uv run python _demos/file-read-demo.py
uv run streamlit run _demos/streamlit-chat-openai.py
```

To add or update dependencies, use `uv add <package>` and commit both
`pyproject.toml` and `uv.lock`.

Note: `simpleaudio` is built from source on macOS. If `uv sync` reports an
Xcode licence error, accept the local Xcode licence first with
`sudo xcodebuild -license`.

# Projects

- [DadGPT](https://github.com/warrendodsworth/dadgpt) using the [Qwen](https://huggingface.co/Qwen) Family of AI Models
