# Gemini ChatBot — Memory + Real-Time Search

A conversational AI built with **Google's Gemini API** (`google-genai` SDK) that:

- 🧠 **Remembers conversation history** — every user message and model response is retained across turns, so the model has full context of the conversation.
- 🌐 **Answers real-time queries** — using Gemini's built-in **Google Search grounding tool**, the model can fetch current information (crypto prices, weather, news, etc.) instead of relying only on its training data.
- 💾 **Persists history to disk** — conversations can be saved and reloaded between sessions.

## Project Structure

```
gemini-chatbot/
├── chatbot.py          # Main chatbot implementation (GeminiChatBot class + CLI)
├── test_chatbot.py      # Demo script exercising memory + real-time search
├── requirements.txt      # Python dependencies
├── .env.example          # Template for your API key
├── .gitignore
└── README.md
```

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/gemini-chatbot.git
cd gemini-chatbot
pip install -r requirements.txt
```

### 2. Get a Gemini API key

Create a free key at [Google AI Studio](https://aistudio.google.com/apikey).

### 3. Configure your API key

```bash
cp .env.example .env
# then edit .env and paste your key
```

Or simply export it in your shell:

```bash
export GEMINI_API_KEY="your-api-key-here"      # macOS/Linux
setx GEMINI_API_KEY "your-api-key-here"         # Windows
```

## Usage

### Run the interactive chatbot

```bash
python chatbot.py
```

Example session:

```
You: What's the current price of Bitcoin?
Gemini: As of right now, Bitcoin (BTC) is trading at approximately $XX,XXX USD...
Sources:
  - CoinDesk: https://www.coindesk.com/price/bitcoin/

You: What about the weather in Mumbai?
Gemini: It's currently XX°C and partly cloudy in Mumbai...

You: history     # view full conversation memory
You: save        # persist history to chat_history.json
You: clear       # wipe memory and start fresh
You: exit        # save and quit
```

### Run the demo/test script

```bash
python test_chatbot.py
```

This demonstrates both required capabilities end-to-end:
1. Two real-time queries (Bitcoin price, Mumbai weather) that need live web data.
2. A two-turn memory test where the second question ("What's my name?") can only be answered using context from the first message.

## How It Works

### Conversation Memory

The `google-genai` SDK's `client.chats.create()` returns a `Chat` object that automatically maintains a running history of every message and response. Each `send_message()` call resends the full prior context to the model, so it can refer back to earlier parts of the conversation. The `GeminiChatBot` class additionally supports:

- `save_history()` — serializes the conversation to a JSON file.
- `_load_history()` — reloads a prior conversation when the bot is re-instantiated, so memory survives program restarts.

### Real-Time Data Retrieval

Real-time capability comes from Gemini's **Google Search grounding tool**, enabled via:

```python
types.Tool(google_search=types.GoogleSearch())
```

passed into `GenerateContentConfig(tools=[...])`. When a query depends on current information, Gemini automatically decides to search the web, retrieves results, and grounds its answer in them — citing sources via `response.candidates[0].grounding_metadata`. No manual search-orchestration code is needed.

## Requirements

- Python 3.9+
- A Gemini API key ([aistudio.google.com](https://aistudio.google.com/apikey))
- `google-genai` Python package (see `requirements.txt`)

## Notes

- Model used by default: `gemini-2.5-flash` (fast, cost-efficient). Swap to `gemini-2.5-pro` in `GeminiChatBot.__init__` for more complex reasoning.
- Google Search grounding is billed separately from text generation — check [Google's current pricing](https://ai.google.dev/pricing) before heavy use.
- `chat_history.json` and `.env` are git-ignored so secrets and personal conversation logs are never committed.
