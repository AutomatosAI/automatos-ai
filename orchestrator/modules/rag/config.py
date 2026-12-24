"""
RAG Module Configuration
========================

Where the RAG service's settings are kept, and its context budget when no setting names one.
"""

# The system_settings category RAG's settings are read from, by key (PRD-293 D14).
RAG_SETTINGS_CATEGORY = "embeddings"
# Tokens of retrieved context a search hands over when no setting names a budget.
CONTEXT_TOKEN_BUDGET = 8000
