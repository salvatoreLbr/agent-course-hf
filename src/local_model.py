"""Settings of the model served locally by LM Studio, read from the .env file."""

import os

from dotenv import load_dotenv

# Must run here: this module is imported before the rest of the configuration
load_dotenv()

# Defaults apply when there is no .env, for example in a fresh clone
LOCAL_MODEL_ID = os.getenv("LOCAL_MODEL_ID", "lm_studio/qwen/qwen3.6-27b")
LOCAL_API_BASE = os.getenv("LOCAL_API_BASE", "http://localhost:1234/v1")
LOCAL_API_KEY = os.getenv("LOCAL_API_KEY", "lm-studio")

# LM Studio parameter that turns reasoning off
NO_REASONING = {"reasoning_effort": "none"}
