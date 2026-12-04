"""Ensure pytest runs stay offline/deterministic even when a local .env configures GEMINI_API_KEY."""

import os

# Setting an empty string prevents python-dotenv load_dotenv(override=False) from
# populating GEMINI_API_KEY from a developer .env during automated offline tests.
os.environ["GEMINI_API_KEY"] = ""
