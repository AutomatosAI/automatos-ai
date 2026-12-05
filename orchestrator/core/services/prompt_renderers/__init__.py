"""The stored prompts' renderers (PRD-294 §4.5): the call a call site makes, with a given text in place of the
stored one.

A prompt test sends each case twice, with the draft and with the live text; ``render_case`` builds both calls the
way production builds them, so the test sends what production would send. ``RenderedCall`` holds the messages and
the tool definitions sent with them.
"""
from core.services.prompt_renderers.call import CaseInputError, RenderedCall, RenderError
from core.services.prompt_renderers.registry import RENDERERS, render_case

__all__ = ["CaseInputError", "RENDERERS", "RenderError", "RenderedCall", "render_case"]
