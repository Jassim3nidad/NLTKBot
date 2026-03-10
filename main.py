"""
Simple Chatbot with Pattern Matching
Natural Language Processing with NLTK - Midterm Activity
Lyceum of the Philippines University
"""

import nltk
import sys

# Download required NLTK data packages
print("Downloading required NLTK resources...")
nltk.download('punkt',                        quiet=True)
nltk.download('punkt_tab',                    quiet=True)
nltk.download('stopwords',                    quiet=True)
nltk.download('wordnet',                      quiet=True)
nltk.download('averaged_perceptron_tagger',   quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('maxent_ne_chunker',            quiet=True)
nltk.download('maxent_ne_chunker_tab',        quiet=True)
nltk.download('words',                        quiet=True)
nltk.download('vader_lexicon',                quiet=True)
print("Resources ready.\n")

from chatbot import NLTKChatbot


def main():
    print("=" * 60)
    print("       NLTK Pattern-Matching Chatbot")
    print("       Lyceum of the Philippines University")
    print("       Natural Language Processing — Midterm Activity")
    print("=" * 60)
    print("\nWelcome! I'm an NLTK-powered chatbot.")
    print("I can answer questions about NLP, Python, and general topics.")
    print("Type 'help' to see what I can do, or 'quit' to exit.\n")

    bot = NLTKChatbot()

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nChatbot: Goodbye! Have a great day!")
            sys.exit(0)

        if not user_input:
            continue

        response = bot.respond(user_input)
        print(f"Chatbot: {response}\n")

        if bot.should_exit:
            break


if __name__ == "__main__":
    main()
