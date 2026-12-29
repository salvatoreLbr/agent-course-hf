"""Parametri del modello servito in locale da LM Studio, letti dal file .env."""

import os

from dotenv import load_dotenv

# Va eseguito qui: questo modulo viene importato prima del resto della configurazione
load_dotenv()

# I default valgono se manca il .env, ad esempio in un nuovo clone
LOCAL_MODEL_ID = os.getenv("LOCAL_MODEL_ID", "lm_studio/qwen/qwen3.6-27b")
LOCAL_API_BASE = os.getenv("LOCAL_API_BASE", "http://localhost:1234/v1")
LOCAL_API_KEY = os.getenv("LOCAL_API_KEY", "lm-studio")

# Parametro di LM Studio che disattiva il ragionamento
NO_REASONING = {"reasoning_effort": "none"}
