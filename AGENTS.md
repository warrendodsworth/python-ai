# Repository Guidelines

## Project Structure & Module Organization

- `demos/` contains standalone Python and Jupyter examples covering JSON, audio, Hugging Face inference, and LangChain.
- `gui-demos/` contains Streamlit apps and a Gradio notebook. Keep interactive examples here.
- `pyproject.toml` declares Python dependencies; `uv.lock` records resolved versions. `README.md` documents setup.
- JSON files are sample data or generated output. Audio demos may create `speech.wav`. There is no dedicated tests or assets directory.

## Build, Test, and Development Commands

Run commands from the repository root:

- `uv sync`: create or update the local environment from the lockfile.
- Open `demos/python-basics.ipynb` for Python fundamentals and `demos/hf-image-captioning-setup.ipynb` for local AI inference. The Python notebook writes `python-basics-data.json` in its working directory.
- `uv run streamlit run gui-demos/streamlit-chat-qwen.py`: launch the hosted Qwen chatbot locally.
- `uv run streamlit run gui-demos/hf-image-to-audio-story.py`: launch the photo-to-narration demo.
- `uv add <package>`: add a dependency; commit both dependency files. OpenAI and Gradio examples may require adding their packages.

There is no build step. Open notebooks using a kernel from the project environment.

## Coding Style & Naming Conventions

- Use four-space indentation and `snake_case` for Python functions and variables. Use uppercase names for constants.
- Use descriptive, hyphenated filenames such as `hf-hosted-and-local-inference.ipynb` and `streamlit-chat-qwen.py`.
- Keep each file focused on a learning goal. Start scripts with a short description and run command; explain the execution flow with concise comments or notebook headings.
- Distinguish hosted inference from local model loading. Remove unused experimental branches when consolidating examples.
- No formatter or linter is currently configured.

## Testing Guidelines

No automated test framework or coverage target is configured. Check changed scripts for syntax, validate notebook JSON, and manually exercise affected demos where dependencies and credentials permit. Report separately whether live API calls or model downloads were tested. Check patches with `git diff --check`.

## Commit & Pull Request Guidelines

Recent commits use short, action-oriented summaries; no strict prefix convention is established. Describe the concrete change, such as `Clarify Hugging Face inference examples`. PRs should explain the learning goal, affected demos, and validation performed. Link relevant issues and include screenshots for visible UI changes.

## Security & Configuration

Keep credentials in the ignored `.env` file. Qwen uses `HUGGINGFACEHUB_API_TOKEN`; OpenAI accepts an API key through its UI. Never commit keys, private prompts, or sensitive notebook outputs. Local model examples may require model access approval and compatible hardware.
