"""
Gemini ChatBot with Conversation Memory and Real-Time Search Grounding
========================================================================

A conversational AI built on Google's Gemini API that:
  1. Remembers conversation history across turns (multi-turn memory).
  2. Retrieves real-time information (prices, weather, news, etc.) using
     Gemini's built-in Google Search grounding tool.
  3. Optionally persists conversation history to disk between sessions.

Author: <your name>
"""

import os
import sys
import json
from datetime import datetime

from google import genai
from google.genai import types


class GeminiChatBot:
    """A chatbot wrapper around the Gemini API with memory + search grounding."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash",
                 history_file: str = "chat_history.json"):
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.history_file = history_file

        # Google Search grounding tool: lets Gemini decide, on its own,
        # when a question needs live web data (price, weather, news, etc.)
        # and fetch it before answering.
        self.search_tool = types.Tool(google_search=types.GoogleSearch())

        self.config = types.GenerateContentConfig(
            tools=[self.search_tool],
            system_instruction=(
                "You are a helpful, concise assistant. Use the Google Search "
                "tool whenever a question depends on real-time or recent "
                "information — for example stock/crypto prices, weather, "
                "news, sports scores, or anything that changes over time. "
                "For general knowledge or conversational questions, answer "
                "directly without searching."
            ),
        )

        # Load any prior saved history, or start a fresh chat session.
        prior_history = self._load_history()
        self.chat = self.client.chats.create(
            model=self.model,
            config=self.config,
            history=prior_history,
        )

    # ------------------------------------------------------------------
    # Core chat
    # ------------------------------------------------------------------
    def send(self, user_message: str) -> str:
        """Send a message to Gemini and return the text response."""
        response = self.chat.send_message(user_message)
        return response.text

    def send_with_sources(self, user_message: str):
        """Send a message and also return any grounding sources used."""
        response = self.chat.send_message(user_message)
        sources = []
        try:
            metadata = response.candidates[0].grounding_metadata
            if metadata and metadata.grounding_chunks:
                for chunk in metadata.grounding_chunks:
                    if chunk.web:
                        sources.append({"title": chunk.web.title, "url": chunk.web.uri})
        except (AttributeError, IndexError):
            pass
        return response.text, sources

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------
    def get_history(self):
        """Return the in-memory conversation history (list of Content objects)."""
        return self.chat.get_history()

    def print_history(self):
        for turn in self.get_history():
            role = turn.role
            text = "".join(part.text for part in turn.parts if part.text)
            print(f"[{role}] {text}\n")

    def save_history(self):
        """Persist conversation history to a JSON file on disk."""
        history = self.get_history()
        data = [
            {
                "role": turn.role,
                "parts": [{"text": p.text} for p in turn.parts if p.text],
            }
            for turn in history
        ]
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(
                {"saved_at": datetime.now().isoformat(), "messages": data},
                f,
                indent=2,
                ensure_ascii=False,
            )

    def _load_history(self):
        """Load saved history from disk, if it exists, as Content objects."""
        if not os.path.exists(self.history_file):
            return []
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            contents = []
            for msg in data.get("messages", []):
                parts = [types.Part(text=p["text"]) for p in msg["parts"]]
                contents.append(types.Content(role=msg["role"], parts=parts))
            return contents
        except (json.JSONDecodeError, KeyError):
            return []

    def clear_history(self):
        """Clear in-memory and on-disk history, starting a fresh session."""
        if os.path.exists(self.history_file):
            os.remove(self.history_file)
        self.chat = self.client.chats.create(model=self.model, config=self.config)


# ----------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------
def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set the GEMINI_API_KEY environment variable first.")
        print('  export GEMINI_API_KEY="your-api-key-here"')
        sys.exit(1)

    bot = GeminiChatBot(api_key)

    print("=" * 60)
    print("Gemini ChatBot — with memory + real-time search")
    print("=" * 60)
    print("Commands: 'exit' to quit | 'history' to view memory")
    print("          'save' to save history | 'clear' to reset\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            bot.save_history()
            print("History saved. Goodbye!")
            break
        if user_input.lower() == "history":
            bot.print_history()
            continue
        if user_input.lower() == "save":
            bot.save_history()
            print(f"History saved to {bot.history_file}\n")
            continue
        if user_input.lower() == "clear":
            bot.clear_history()
            print("Conversation history cleared.\n")
            continue

        reply, sources = bot.send_with_sources(user_input)
        print(f"\nGemini: {reply}\n")
        if sources:
            print("Sources:")
            for s in sources:
                print(f"  - {s['title']}: {s['url']}")
            print()


if __name__ == "__main__":
    main()
