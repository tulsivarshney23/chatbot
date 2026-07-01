"""
Demo script: shows the chatbot's two key capabilities in action.

  1. Conversation memory  -> a multi-turn exchange where the second
     question only makes sense given the first answer.
  2. Real-time search     -> questions that require live data
     (Bitcoin price, Mumbai weather) which Gemini cannot know from
     training data alone.

Run:
    export GEMINI_API_KEY="your-api-key-here"
    python test_chatbot.py
"""

import os
import sys

from chatbot import GeminiChatBot


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set the GEMINI_API_KEY environment variable first.")
        sys.exit(1)

    # Use a throwaway history file so repeated test runs don't pollute
    # your real conversation history.
    bot = GeminiChatBot(api_key, history_file="demo_history.json")

    print("### 1. Real-time search grounding ###\n")

    q1 = "What is the current price of Bitcoin in USD?"
    print(f"You: {q1}")
    reply, sources = bot.send_with_sources(q1)
    print(f"Gemini: {reply}")
    if sources:
        print("Sources:", [s["url"] for s in sources])
    print()

    q2 = "What's the weather like in Mumbai right now?"
    print(f"You: {q2}")
    reply, sources = bot.send_with_sources(q2)
    print(f"Gemini: {reply}")
    if sources:
        print("Sources:", [s["url"] for s in sources])
    print()

    print("### 2. Conversation memory ###\n")

    q3 = "My name is Alex and I'm researching renewable energy."
    print(f"You: {q3}")
    print(f"Gemini: {bot.send(q3)}\n")

    q4 = "What's my name, and what am I researching?"
    print(f"You: {q4}")
    print(f"Gemini: {bot.send(q4)}\n")

    print("### Full stored history ###\n")
    bot.print_history()

    # Clean up the demo history file so re-running starts fresh.
    if os.path.exists("demo_history.json"):
        os.remove("demo_history.json")


if __name__ == "__main__":
    main()
