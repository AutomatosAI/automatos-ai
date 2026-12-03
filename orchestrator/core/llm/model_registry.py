"""
Model Registry Service (PRD-15)
================================

Service for managing and querying available LLM models from different providers.
Provides model discovery and each model's metadata.

Author: Automatos AI
Date: 2025-10-06
"""

import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from sqlalchemy.orm import Session
from core.models import LLMModel


logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """
    Model information with capabilities and metadata.
    Provides a clean interface for working with model data.
    """
    id: int
    provider: str
    model_id: str
    display_name: str
    model_family: str
    context_window: int
    max_output_tokens: int
    input_cost_per_1k: float
    output_cost_per_1k: float
    capabilities: Dict[str, str]
    recommended_for: List[str]
    supports_functions: bool
    supports_vision: bool
    supports_streaming: bool
    status: str
    description: str = ""


class ModelRegistry:
    """
    Registry for managing available LLM models.

    Features:
    - Query models by provider or status
    - Look up one model's metadata (sizes, prices, capabilities)

    Example:
        registry = ModelRegistry(db_session)
        models = registry.get_all_models(provider='openai')
        model = registry.get_model('openai/gpt-5.5')
    """
    
    def __init__(self, db_session: Session, workspace_id: Any = None):
        """
        Initialize model registry.
        
        Args:
            db_session: SQLAlchemy database session
            workspace_id: The caller's workspace (PRD-285 §5.4): it lists and looks up only the
                ``own_server`` rows of the server that serves it; with none, only the install's.
        """
        self.db = db_session
        self.workspace_id = workspace_id
        self._cache: Optional[Dict[str, ModelInfo]] = None
        self.logger = logging.getLogger(__name__)
    
    def get_all_models(self, 
                      provider: Optional[str] = None, 
                      status: str = 'active') -> List[ModelInfo]:
        """
        Get all available models, optionally filtered.
        
        Args:
            provider: Filter by provider (openai, anthropic, huggingface)
            status: Filter by status (active, deprecated, beta)
            
        Returns:
            List of ModelInfo objects
        """
        query = self.db.query(LLMModel).filter(LLMModel.status == status, self._listed())
        
        if provider:
            query = query.filter(LLMModel.provider == provider)
        
        models = query.order_by(LLMModel.provider, LLMModel.display_name).all()
        result = [self._model_to_info(m) for m in models]
        
        self.logger.info(f"Retrieved {len(result)} models (provider={provider}, status={status})")
        return result
    
    def get_model(
        self,
        model_id: str,
        provider: Optional[str] = None,
        *,
        active_only: bool = True,
    ) -> Optional[ModelInfo]:
        """
        Get specific model by ID.
        
        Args:
            model_id: Unique model identifier (e.g., 'gpt-4', 'claude-3-opus-20240229')
            provider: Optional serving provider slug to disambiguate routes
            active_only: When True (default), restrict lookup to ``status == 'active'`` rows
            
        Returns:
            ModelInfo if found, None otherwise
        """
        from core.llm.model_size import not_own_server_clause
        from core.llm.providers import model_is_deployment_name, normalize_slug

        route = normalize_slug(provider) if provider else None
        # PRD-285 §5.4: on your own model server only the row for the server that serves the
        # caller's workspace, never another provider's row or a row found by name alone; on Azure only
        # the deployment the caller's workspace named (PRD-287 US-204).
        if model_is_deployment_name(route):
            return self._named_model(model_id, route)
        # PRD-236 W1: a vendor id may exist once per serving provider; prefer
        # the caller's route, then OpenRouter's row, then any row.
        q = self.db.query(LLMModel).filter(LLMModel.model_id == model_id)
        if active_only:
            q = q.filter(LLMModel.status == "active")
        model = None
        if route:
            model = q.filter(LLMModel.serving_provider == route).first()
        if model is None:
            # PRD-285 §5.4: a name alone never selects a row on your own model server (it is one server's),
            # nor a deployment a workspace named (PRD-287 US-204)
            q = q.filter(not_own_server_clause())
            model = q.filter(LLMModel.serving_provider == "openrouter").first() or q.first()
        
        if model:
            self.logger.debug(f"Found model: {model_id}")
            return self._model_to_info(model)
        
        self.logger.warning(f"Model not found: {model_id}")
        return None
    
    def _listed(self):
        """The rows this registry's caller may see (PRD-285 §5.4): every row not on ``own_server``,
        and the ``own_server`` rows of the server that serves its workspace (the install's with none)."""
        from core.llm.own_server_models import install_rows_clause, listed_clause

        if self.workspace_id is None:
            return install_rows_clause()
        return listed_clause(self.db, self.workspace_id)

    def _named_model(self, model_id: str, route: str) -> Optional[ModelInfo]:
        """The caller's workspace's row on a provider whose model names are the customer's own: on
        ``own_server`` the row for the server that serves it, on Azure the deployment it named, else the
        install's of that name (PRD-287 US-307); else None.

        ``named_row`` reads active rows only, so ``active_only`` changes nothing here."""
        from core.llm.own_server_models import named_row

        row = named_row(self.db, model_id, self.workspace_id, route)
        if row is None:
            self.logger.warning(f"Model not found on {route}: {model_id}")
            return None
        return self._model_to_info(row)

    def get_models_by_provider(self, provider: str) -> List[ModelInfo]:
        """
        Get all models for a specific provider.
        
        Args:
            provider: Provider name (openai, anthropic, huggingface)
            
        Returns:
            List of ModelInfo objects
        """
        return self.get_all_models(provider=provider)
    
    def _model_to_info(self, model: LLMModel) -> ModelInfo:
        """
        Convert database model to ModelInfo dataclass.
        
        Args:
            model: LLMModel database object
            
        Returns:
            ModelInfo dataclass
        """
        return ModelInfo(
            id=model.id,
            provider=model.provider,
            model_id=model.model_id,
            display_name=model.display_name,
            model_family=model.model_family or '',
            context_window=model.context_window,
            max_output_tokens=model.max_output_tokens,
            input_cost_per_1k=float(model.input_cost_per_1k_tokens or 0),
            output_cost_per_1k=float(model.output_cost_per_1k_tokens or 0),
            capabilities=model.capabilities or {},
            recommended_for=model.recommended_for or [],
            supports_functions=model.supports_functions or False,
            supports_vision=model.supports_vision or False,
            supports_streaming=model.supports_streaming or True,
            status=model.status or 'active',
            description=model.description or ''
        )
    
    def refresh_cache(self):
        """Refresh the internal cache (if implemented)"""
        self._cache = None
        self.logger.info("Model cache refreshed")


# Convenience function for quick access
def get_model_registry(db_session: Session, workspace_id: Any = None) -> ModelRegistry:
    """
    Get a ModelRegistry instance.
    
    Args:
        db_session: SQLAlchemy database session
        workspace_id: The caller's workspace (PRD-285 §5.4), when it has one
        
    Returns:
        ModelRegistry instance
    """
    return ModelRegistry(db_session, workspace_id)

