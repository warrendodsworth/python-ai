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
uv run streamlit run gui-demos/streamlit-chat-openai.py
```

The `demos` folder contains Python and AI learning examples. Interactive UI
examples are in `gui-demos`.

Start with `demos/python-basics.ipynb` for dictionaries, JSON files and audio.
Then use `demos/hf-image-captioning-setup.ipynb` for GPU selection and local AI
inference, followed by `demos/hf-hosted-and-local-inference.ipynb`.

To add or update dependencies, use `uv add <package>` and commit both
`pyproject.toml` and `uv.lock`.

Note: `simpleaudio` is built from source on macOS. If `uv sync` reports an
Xcode licence error, accept the local Xcode licence first with
`sudo xcodebuild -license`.

# Projects

- [DadGPT](https://github.com/warrendodsworth/dadgpt) using the [Qwen](https://huggingface.co/Qwen) Family of AI Models
