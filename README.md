# J.A.R.V.I.S. — a tool-using personal AI assistant

Jarvis is a personal assistant that runs on your own computer. You can type to it, talk
to it, or use it from a browser. It answers questions, does exact math, checks the
weather, looks things up on Wikipedia, sets reminders, opens apps and websites, and
remembers what you tell it between sessions.

It has two "brains":

* **Claude brain (online).** An agent loop over the Claude API. The model decides
  which tools to call, Jarvis runs them locally and sends back the results, and this
  repeats until the model can answer.
* **Offline brain.** A Naive Bayes intent classifier and rule-based slot filler,
  both written from scratch. It needs no network and no API key.

By default the two are combined. Jarvis uses Claude when it can reach the API and
switches to the offline brain for any turn where the network or the API fails.

```
you › remember that my IELTS exam is on 12 March
  ✓ remember(fact='my IELTS exam is on 12 March')
jarvis › Saved as memory #1.
you › remind me in 20 minutes to revise vocabulary
  ✓ set_reminder(message='revise vocabulary', when='in 20 minutes')
jarvis › Reminder #1 set for Mon 30 Nov 21:25: revise vocabulary
you › what's the weather in Toronto
  ✓ get_weather(city='toronto')
jarvis › Toronto, Canada: overcast, 5.3°C (feels -0.1°C), humidity 75%, wind 23.3 km/h. ...
```

## Project history

- **2023:** the first Jarvis was our final year project (Usama Shoukat and Muhammad
  Haris, Govt. Graduate College of Science, Faisalabad, supervised by Shehroz Anwar).
  It was a keyword-based voice assistant built from an online tutorial. The original
  GitHub account was later deleted.
- **2025:** the original code was uploaded again to a new account: [JarvisAI-YouTube-main](https://github.com/usamashoukatcs/JarvisAI-YouTube-main).
- **2026:** this repository is a full rebuild with a new design, which this README
  describes.

## Features

| Area | What it does |
|---|---|
| Agent loop | Hand-written tool-use loop over the Claude Messages API: handles several tool calls in one turn, returns errors to the model, caps the number of rounds, handles refusals, rolls back history when a request fails, and uses prompt caching |
| Tool registry | `@tool` decorator that builds JSON Schema from Python type hints and docstrings, validates and converts arguments, and asks before running risky tools |
| Offline NLU | Multinomial Naive Bayes over word, bigram and character-trigram features, with Laplace smoothing and softmax confidence. Reaches about 83% accuracy in stratified 5-fold cross-validation on 18 intents |
| Long-term memory | SQLite store with a from-scratch **Okapi BM25** ranker. Memories that match the current turn are added to the prompt automatically (retrieval-augmented generation) |
| Reminders | Natural time parsing ("in half an hour", "tomorrow at 9am"). Reminders persist in SQLite and a background scheduler thread fires them |
| Safe calculator | Evaluates math by walking the AST, never with `eval`. Blocks code injection and expressions too large to compute |
| Voice | Speech-to-text (SpeechRecognition) and text-to-speech (pyttsx3, then `spd-say`/`espeak`/`say`), with wake-word detection. Falls back to text if no microphone is found |
| Web UI | Local chat page built only on the standard library. Shows which tools ran, supports browser speech input and output, pops up reminders, and has an "allow actions" switch |
| Quality | 80 tests, ruff lint and format, GitHub Actions CI on Python 3.11 to 3.13 |

## Architecture

```mermaid
flowchart LR
    subgraph Interfaces
        CLI[CLI / REPL]
        VOICE[Voice loop]
        WEB[Web UI]
    end
    CLI --> A[Assistant]
    VOICE --> A
    WEB --> A
    A --> H{Hybrid brain}
    H -- API reachable --> C[Claude brain<br/>agent loop]
    H -- offline / API error --> O[Offline brain<br/>Naive Bayes + slots]
    C --> R[Tool registry]
    O --> R
    R --> T1[calculator · units · time]
    R --> T2[weather · Wikipedia]
    R --> T3[files · system · apps*]
    R --> M[(SQLite memory<br/>BM25 recall)]
    S[Reminder scheduler thread] --> M
    S -. notify .-> Interfaces
```
<sub>* tools that act on the outside world ask for confirmation first</sub>

```
src/jarvis/
├── assistant.py        wiring: config, memory, tools, scheduler, brain choice
├── brains/
│   ├── claude.py       agent loop over the Claude Messages API
│   ├── offline.py      intent → slots → tool dispatch
│   └── hybrid.py       online first, offline on failure
├── tools/
│   ├── registry.py     @tool decorator, schema generation, validation, permissions
│   ├── builtin.py      the 16 built-in skills
│   └── calculator.py   AST-based safe evaluator
├── nlu/
│   ├── classifier.py   Naive Bayes + stratified k-fold evaluation
│   ├── slots.py        slot filling
│   └── data/intents.json  413 labelled training utterances
├── memory/
│   ├── store.py        SQLite: memories, reminders, conversation log
│   └── retrieval.py    Okapi BM25
├── scheduler.py        reminder thread
├── timeparse.py        "in 10 minutes" → datetime
├── voice.py            speech in/out with fallbacks
├── web/                standard-library HTTP server + single-page UI
└── cli.py              entry point
```

## Quick start

Requires Python 3.11 or newer.

```bash
git clone <your-repo-url> jarvis && cd jarvis
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[llm,dev]"          # add ,voice for microphone support

jarvis --offline                     # works right away, no key needed
export ANTHROPIC_API_KEY=sk-ant-...  # unlocks the Claude brain
jarvis                               # hybrid mode (default)
jarvis serve                         # web UI on http://127.0.0.1:8765
jarvis --voice                       # say "Jarvis, what time is it?"
jarvis ask "what is 2^32"            # one-off question
jarvis eval-nlu                      # cross-validate the offline classifier
```

REPL commands: `/tools`, `/stats` (memory counts and token usage), `/reset`, `/quit`.

### Configuration

Settings come from the defaults, then `~/.jarvis/config.toml`, then `JARVIS_*`
environment variables. Later sources override earlier ones.

```toml
user_name = "Ada"
model = "claude-opus-5-5"
effort = "low"              # low | medium | high: higher means deeper thinking but slower replies
voice_enabled = false
require_confirmation = true
web_port = 8765
```

## How the pieces work

### The agent loop (`brains/claude.py`)

1. BM25 looks up the three stored memories most relevant to the message and adds them
   to the user turn inside `<possibly_relevant_memories>` tags.
2. The request goes out with every tool schema. The system prompt and tool list stay
   the same for the whole session, and history is only ever appended to, so the
   prompt cache stays valid from turn to turn.
3. If `stop_reason == "tool_use"`, Jarvis runs every requested tool and sends all the
   results back in a **single** message. Each result is matched to its request by
   `tool_use_id`, and failures are marked `is_error`.
4. The loop stops when the model gives a final answer, refuses, or reaches
   `max_tool_rounds`. That last limit stops a misbehaving model from looping forever.
5. If a request fails, the history added during that turn is removed, so one network
   error does not break the rest of the conversation.

### Tool registry (`tools/registry.py`)

Adding a skill takes one decorated function:

```python
@reg.tool(risk=Risk.CONFIRM)
def open_website(url: str) -> str:
    """Open a website in the default browser.

    Args:
        url: Full URL or a bare domain such as "youtube.com".
    """
```

The registry reads the signature and docstring and produces the JSON Schema the model
sees: types, `enum` values from `Literal`, defaults, required fields and argument
descriptions. Every call is checked against that schema before it runs. Because a
model can produce bad arguments, they are validated before they reach any code.

### Offline intent classifier (`nlu/classifier.py`)

Multinomial Naive Bayes, written without scikit-learn:

* features: word unigrams, word bigrams, and character trigrams of each word, which
  makes it tolerant of typos ("wheather" still maps to weather). Numbers are replaced
  by one placeholder token.
* Laplace smoothing (α = 0.1, chosen by cross-validation), with scoring done in log
  space
* softmax over class scores to get a confidence value. Below 0.45, Jarvis asks you to
  rephrase instead of guessing.

`jarvis eval-nlu` runs stratified 5-fold cross-validation and prints per-intent
precision, recall and F1 plus the most common confusions. Current result: **accuracy
0.83, macro-F1 0.83** on 413 utterances. Most remaining errors are `remember` and
`recall` being mistaken for each other. That is expected, because the two use almost
the same words. The online brain has no trouble with it.

Feature choices were compared by cross-validation, not picked by hand:

| features | α | CV accuracy |
|---|---|---|
| words + bigrams | 0.5 | 0.65 (first dataset, 197 examples) |
| + char 3-grams, number placeholder, binary counts | 0.1 | 0.70 (197 examples) |
| same, dataset grown to 413 examples | 0.1 | **0.83** |

The biggest gain came from collecting more training data, not from changing the
features.

### Memory retrieval (`memory/retrieval.py`)

Okapi BM25 with `k1 = 1.5` and `b = 0.75`, plus a small suffix stemmer and stop-word
list. Recall compares the query with each memory's text and tags. Rare words like
"IELTS" count for much more than common ones.

## Security notes

* No `eval`: the calculator only evaluates a whitelist of AST nodes, and limits
  exponent and factorial sizes.
* Tools that act on the outside world (`open_website`, `open_application`,
  `write_note_file`) need explicit confirmation. In the web UI that means ticking
  "allow actions".
* `open_website` only accepts `http` and `https` URLs. `open_application` only runs
  executables found on `PATH`, with no shell.
* The web UI listens only on 127.0.0.1, limits request size, and inserts all text with
  `textContent`, so a model reply cannot inject HTML.
* The web UI only answers requests whose `Host` is `localhost`, `127.0.0.1` or `::1`, and
  whose `Origin` (if sent) is the UI itself. Chat requests must be `application/json`.
  This stops other websites from sending commands with a simple form or `text/plain`
  POST, and stops DNS-rebinding pages from reading memory.
* Server errors return a generic message. Details go to the log only.
* API keys are read from the environment and never written to disk.

## Testing

```bash
pytest            # 80 tests, ~3 s, no network or API key needed
ruff check src tests && ruff format --check src tests
```

The agent loop is tested against a scripted fake Claude client. The tests cover
multiple tool calls per turn, tool errors, unknown tools, refusals, the round limit, history
rollback, offline fallback, and memory added to the prompt. None of them call the real
API or cost anything.

## Roadmap

- Local embedding model for semantic memory search alongside BM25
- Streaming replies so speech can start before the full answer arrives
- Plugin discovery through entry points so third-party skills can be installed with pip
- Calendar and email integration through MCP servers

## License

MIT
