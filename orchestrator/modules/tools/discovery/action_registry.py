"""
Action Registry (PRD-64)
========================

Central registry for platform actions that Auto can discover and execute.
Each ActionDefinition describes a platform operation with its parameters,
permission level, and OpenAI function schema.

Usage:
    registry = get_action_registry()
    all_actions = registry.get_all()
    openai_tools = registry.to_openai_tools()
"""

import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# PRD-295 S0.3: unified permission vocabulary across built-in actions, partner packs,
# MCP-Out tools, and Composio actions ("write" remains a backward-compatible alias for
# "internal_write").
VALID_PERMISSION_LEVELS = frozenset({
    "read",
    "write",
    "internal_write",
    "external_write",
    "destructive",
})
MUTATING_PERMISSION_LEVELS = frozenset({
    "write",
    "internal_write",
    "external_write",
    "destructive",
})

_scoped_actions: ContextVar[Optional[Dict[str, "ActionDefinition"]]] = ContextVar(
    "scoped_action_definitions", default=None
)


def normalize_permission_level(level: Optional[str]) -> Optional[str]:
    """Normalize ``"write"`` to ``"internal_write"`` while preserving all other levels."""
    if level is None:
        return None
    cleaned = str(level).strip().lower()
    if cleaned == "write":
        return "internal_write"
    return cleaned


def is_mutating_permission(level: Optional[str]) -> bool:
    """True when ``level`` represents any non-read mutation (internal/external write or destructive)."""
    if level is None:
        return False
    return str(level).strip().lower() in MUTATING_PERMISSION_LEVELS


@contextmanager
def scoped_action_definition(action: "ActionDefinition") -> Iterator[None]:
    """Temporarily expose a dynamic connector/MCP ``ActionDefinition`` in this task's context."""
    current = dict(_scoped_actions.get() or {})
    current[action.name] = action
    token = _scoped_actions.set(current)
    try:
        yield
    finally:
        _scoped_actions.reset(token)

# PRD-251B US-B106 (B3, off means invisible): the action categories the current turn's
# workspace is not shown (Socials while it is off for it). A turn's entry sets them
# (hidden_scope) for the listings it cannot hand them to; every listing reads them
# beside its own exclude_categories.
_turn_hidden: ContextVar[Optional[Tuple[str, ...]]] = ContextVar("hidden_action_categories", default=None)


@contextmanager
def hidden_scope(categories: Optional[Iterable[str]]):
    """Hide ``categories`` from every action listing for the duration of the block."""
    token = _turn_hidden.set(tuple(categories or ()))
    try:
        yield
    finally:
        _turn_hidden.reset(token)


def turn_hidden() -> Optional[Tuple[str, ...]]:
    """The categories the current turn hides, or None outside a ``hidden_scope``."""
    return _turn_hidden.get()


def hidden_categories_now(extra: Optional[Iterable[str]] = None) -> Set[str]:
    """The categories hidden here: the turn's (``hidden_scope``) and ``extra``."""
    return set(_turn_hidden.get() or ()) | set(extra or ())


# Thread-safe singleton
_registry_lock = threading.Lock()
_registry_instance: Optional["ActionRegistry"] = None


@dataclass
class ActionDefinition:
    """Definition of a platform action that Auto can execute.

    PRD-268 US-C02a: ``permission_level`` has no default. The check-in lane runs only
    what is labelled read, so every definition states its level, and one that states
    none is refused when it is built (at registration), naming the action.
    """

    name: str                           # e.g. "platform_list_agents"
    description: str                    # For embedding + LLM tool description
    category: str                       # "agents", "analytics", "recipes", etc.
    parameters: Dict[str, Any]          # OpenAI function parameters schema
    permission_level: str               # "read" | "write" | "internal_write" | "external_write" | "destructive"
    requires_confirmation: bool = False
    workspace_scoped: bool = True
    admin_only: bool = False
    # PRD-143: observability/oversight tier. Fail-closed — every listing/
    # selection path excludes these unless include_super_admin=True is
    # passed explicitly (opt-in include, unlike admin_only's opt-in exclude).
    super_admin_only: bool = False
    promoted: bool = False
    tags: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    # F078: whether the action can run on THIS server — a monitoring backend
    # that is configured, an API with its credentials. None = always. An action
    # that can only error is never offered (the rule _offerable_candidates
    # applies to a Composio tool without Composio); calling it still refuses.
    available: Optional[Callable[[], bool]] = None
    # F182 (night 6): what platform_execute does with a key the schema does not
    # declare. It refuses the key, because the handler would drop it and report
    # success (a run started with no inputs, an update that changed nothing).
    # ``accepts`` lists the undeclared keys the handler does read (an older or
    # alternative name of a declared one), which pass. ``misplaced`` maps a key
    # models send here by mistake to where it goes: one of this action's
    # parameters (the refusal shows the call with the value moved there), or a
    # sentence naming the action it belongs to.
    accepts: Tuple[str, ...] = ()
    misplaced: Dict[str, str] = field(default_factory=dict)
    # PRD-297 US-201: set when this action was registered by a built-in module via ModuleHost.add_tool.
    # Kept out of generic ActionRegistry listings so only agents working with the module (while on) see it,
    # while ActionRegistry.get(name) resolves it for confirmation cards, policy plane and room checks.
    built_in_module_id: Optional[str] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "ActionDefinition":
        """Refuse a definition that states no permission_level, naming the action.

        A copy or an unpickle calls ``__new__`` with no arguments, so only a
        construction is checked.
        """
        level_at = [f.name for f in fields(cls)].index("permission_level")
        if (args or kwargs) and len(args) <= level_at and "permission_level" not in kwargs:
            name = kwargs.get("name", args[0] if args else None)
            raise TypeError(
                f"ActionDefinition {name!r} states no permission_level: give it read, write or destructive"
            )
        return super().__new__(cls)

    def __post_init__(self) -> None:
        if self.permission_level not in VALID_PERMISSION_LEVELS:
            raise ValueError(
                f"ActionDefinition {self.name!r} has invalid permission_level {self.permission_level!r}; "
                f"expected one of {sorted(VALID_PERMISSION_LEVELS)}"
            )

    def is_available(self) -> bool:
        if self.available is None:
            return True
        try:
            return bool(self.available())
        except Exception as e:  # a broken check hides the action, never the surface
            logger.warning(f"[ActionRegistry] availability check for {self.name} failed: {e}")
            return False

    def to_openai_schema(self) -> Dict[str, Any]:
        """Convert to OpenAI function calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def action_is_available(action: Any) -> bool:
    """F078: whether an action — or any object standing in for one — can run
    here. Read like the role flags: an object without the check is available."""
    check = getattr(action, "is_available", None)
    return check() if callable(check) else True


class ActionRegistry:
    """
    Registry of all platform actions available to Auto.

    Thread-safe. Actions are registered at startup and queried at runtime.
    Supports filtering by category and permission level.
    """

    def __init__(self):
        self._actions: Dict[str, ActionDefinition] = {}
        self._initialized = False

    def _ensure_initialized(self):
        """Lazy-load platform + workspace actions on first access."""
        if not self._initialized:
            from .platform_actions import register_all_actions
            register_all_actions(self)  # includes workspace actions
            self._initialized = True
            logger.info(f"[ActionRegistry] Initialized with {len(self._actions)} actions (platform + workspace)")

    def register(self, action: ActionDefinition) -> None:
        """Register a platform action."""
        if action.name in self._actions:
            logger.warning(f"[ActionRegistry] Overwriting existing action: {action.name}")
        self._actions[action.name] = action

    def unregister(self, name: str) -> Optional[ActionDefinition]:
        """Remove a registered action by name (used by built-in module test resets)."""
        return self._actions.pop(name, None)

    def _core_actions(self) -> List[ActionDefinition]:
        """Actions offered through the core surface (excludes per-module built-in tools)."""
        return [a for a in self._actions.values() if a.built_in_module_id is None]

    def get(self, name: str) -> Optional[ActionDefinition]:
        """Get an action by name (checking task-scoped dynamic connector definitions first)."""
        scoped = _scoped_actions.get()
        if scoped and name in scoped:
            return scoped[name]
        self._ensure_initialized()
        return self._actions.get(name)

    def get_all(self) -> List[ActionDefinition]:
        """Get all registered core actions."""
        self._ensure_initialized()
        return self._core_actions()

    def get_by_category(self, category: str) -> List[ActionDefinition]:
        """Get core actions filtered by category."""
        self._ensure_initialized()
        return [a for a in self._core_actions() if a.category == category]

    def get_by_tags(self, tags: List[str]) -> List[ActionDefinition]:
        """Get core actions whose tags intersect any of *tags* (OR semantics)."""
        self._ensure_initialized()
        wanted = set(tags)
        return [a for a in self._core_actions() if wanted.intersection(a.tags)]

    def get_by_permission(self, level: str) -> List[ActionDefinition]:
        """Get core actions filtered by permission level."""
        self._ensure_initialized()
        return [a for a in self._core_actions() if a.permission_level == level]

    def to_openai_tools(
        self,
        permission_filter: Optional[str] = None,
        include_super_admin: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Convert all actions to OpenAI function calling format.

        Args:
            permission_filter: Optional - only include actions with this permission level
            include_super_admin: Fail-closed — super_admin_only actions are
                excluded unless this is explicitly True.
        """
        self._ensure_initialized()
        actions = [
            a for a in self._core_actions()
            if (include_super_admin or not a.super_admin_only) and action_is_available(a)
        ]
        if permission_filter:
            actions = [a for a in actions if a.permission_level == permission_filter]
        return [a.to_openai_schema() for a in actions]

    def get_promoted(self) -> List[ActionDefinition]:
        """Get all core actions marked as promoted."""
        self._ensure_initialized()
        return [a for a in self._core_actions() if a.promoted]

    def to_first_class_schemas(
        self,
        exclude_admin: bool = False,
        include_super_admin: bool = False,
        first_class_names: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return OpenAI function schemas for promoted actions.

        Promoted actions get their own first-class tool schemas instead of
        going through the platform_execute dispatcher.

        Args:
            exclude_admin: If True, admin_only promoted actions are excluded
                (non-admin callers won't get schemas for admin tools).
            include_super_admin: Fail-closed — super_admin_only actions are
                excluded unless this is explicitly True.
            first_class_names: PRD-232 US-014 (promotion-as-prior) — when given,
                ONLY promoted actions whose name is in this set attach first-class
                (the config pins + whatever ranked into the query surface). Every
                other promoted action is reachable via the platform_execute
                dispatcher enum instead. When None, legacy behaviour: every promoted
                action attaches first-class (unconditional-all-promoted). Role/tier
                filters below ALWAYS run, so a set can never re-admit an admin/su
                action the caller isn't entitled to.
        """
        self._ensure_initialized()
        hidden = hidden_categories_now()
        promoted = [a for a in self._core_actions() if a.promoted and a.category not in hidden and action_is_available(a)]
        if first_class_names is not None:
            promoted = [a for a in promoted if a.name in first_class_names]
        if not include_super_admin:
            promoted = [a for a in promoted if not a.super_admin_only]
        if exclude_admin:
            promoted = [a for a in promoted if not a.admin_only]
        return [a.to_openai_schema() for a in promoted]

    def _eligible_names(
        self, exclude_admin: bool, exclude_promoted: bool, include_super_admin: bool, excluded: Set[str], hidden: Set[str],
    ) -> List[str]:
        """The names the dispatcher may offer, sorted: the role and tier gates (the su filter
        runs BEFORE any allow-list, so no fallback can re-admit su actions), less the names
        attached first-class this turn (US-014) and the hidden categories (PRD-251B US-B106),
        and only what can run here (F078)."""
        return sorted(
            a.name for a in self._core_actions()
            if (not exclude_promoted or not a.promoted)
            and (not exclude_admin or not a.admin_only)
            and (include_super_admin or not a.super_admin_only)
            and a.name not in excluded
            and a.category not in hidden
            and action_is_available(a)
        )

    @staticmethod
    def _narrowed(valid: List[str], pool: List[str], allowed_names: Optional[List[str]]) -> List[str]:
        """PRD-138 US-008: the ranker's allow-list narrows the enum (the gates above ran
        first). None keeps the full enum; an empty list, or an intersection the gates left
        empty, falls back to it with a warning: never a schema with zero options."""
        if allowed_names is None:
            return valid
        if len(allowed_names) == 0:
            logger.warning(
                "[ActionRegistry] to_dispatcher_schema(allowed_names=[]) — "
                "empty allow-list, falling back to full enum"
            )
            return valid
        allow_set = set(allowed_names)
        narrowed = [n for n in pool if n in allow_set]
        if not narrowed:
            logger.warning(
                "[ActionRegistry] to_dispatcher_schema: allowed_names "
                "intersection is empty after permission filters, "
                "falling back to full enum"
            )
            return valid
        return narrowed

    @staticmethod
    def _dispatcher_tool(enum_actions: List[str]) -> Dict[str, Any]:
        """The platform_execute tool schema over ``enum_actions`` (no enum when empty)."""
        action_property: Dict[str, Any] = {
            "type": "string",
            "description": "The exact platform action name (e.g. 'platform_configure_agent_heartbeat')",
        }
        if enum_actions:
            action_property["enum"] = enum_actions

        return {
            "type": "function",
            "function": {
                "name": "platform_execute",
                "description": (
                    "Execute an internal Automatos platform action: 'action' names it and "
                    "'params' carries that action's own parameters as an object. The "
                    "platform actions section of your system prompt lists each action with "
                    "its parameters."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": action_property,
                        "params": {
                            "type": "object",
                            "description": (
                                "The action's parameters as a JSON object, including every "
                                "parameter the action lists as required."
                            ),
                        },
                    },
                    "required": ["action", "params"],
                },
            },
        }

    def to_dispatcher_schema(
        self,
        exclude_admin: bool = False,
        exclude_promoted: bool = True,
        allowed_names: Optional[List[str]] = None,
        include_super_admin: bool = False,
        allow_promoted_in_allowlist: bool = False,
        exclude_names: Optional[Set[str]] = None,
        exclude_categories: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """
        Return a SINGLE OpenAI tool schema (platform_execute) that wraps
        all platform actions behind one dispatcher.

        Args:
            exclude_admin: If True, admin_only actions are excluded from the
                dispatcher (non-admin callers won't see them).
            exclude_promoted: If True (default), promoted actions are excluded
                from the dispatcher since they have first-class schemas.
            allowed_names: Optional whitelist applied AFTER admin/promoted
                filters. When None, the enum exposes every eligible action
                (legacy behavior). When a non-empty list, the enum is the
                intersection of (admin/promoted-filtered actions) and
                ``allowed_names``. When an empty list, falls back to the full
                enum and logs a WARNING — empty list is treated as "ranker
                returned nothing", not "block everything", so the LLM is
                never left with zero callable actions.
            include_super_admin: Fail-closed — super_admin_only actions are
                excluded from the enum (and from every fallback path)
                unless this is explicitly True.
            allow_promoted_in_allowlist: PR-B (tool-surface review) — when
                True, names in ``allowed_names`` that are promoted may enter
                the enum despite ``exclude_promoted`` (role filters still
                apply first). Used by the closed-pins fallback, whose pin set
                (platform_find_tools et al.) is largely promoted; without
                this the pins would intersect to nothing and fall open to
                the full enum — the exact failure the mode exists to stop.
            exclude_names: PRD-232 US-014 (promotion-as-prior) — names to keep
                OUT of the enum because they are attached FIRST-CLASS this turn
                (the config pins + whatever promoted actions ranked into the
                surface). Applied AFTER the role/su filters, alongside
                ``exclude_promoted=False`` so the remaining (non-first-class)
                promoted actions stay reachable in the enum like any action.
            exclude_categories: PRD-251B US-B106 — whole categories kept out of the
                enum and of every fallback below, with the role filters: a feature
                switched off for the workspace (Socials) is not offered at all.
        """
        self._ensure_initialized()
        excluded = set(exclude_names or ())
        hidden = hidden_categories_now(exclude_categories)
        valid_actions = self._eligible_names(exclude_admin, exclude_promoted, include_super_admin, excluded, hidden)
        # PR-B: the closed-pins fallback's pins are largely promoted: the same gates, promoted admitted.
        pool = (
            self._eligible_names(exclude_admin, False, include_super_admin, excluded, hidden)
            if allow_promoted_in_allowlist and exclude_promoted
            else valid_actions
        )
        narrowed_actions = self._narrowed(valid_actions, pool, allowed_names)

        # F025: what the model is STEERED to this turn, published for the
        # caller to render as a late system line, and — when the cache-stable
        # dial is on — kept OUT of the tool block so its bytes never move.
        from modules.tools.turn_narrowing import publish_narrowed_actions, enum_is_cache_stable

        if allowed_names and narrowed_actions != valid_actions:
            publish_narrowed_actions(narrowed_actions)
        enum_actions = valid_actions if enum_is_cache_stable() else narrowed_actions

        return self._dispatcher_tool(enum_actions)

    def build_prompt_summary(
        self,
        exclude_admin: bool = False,
        exclude_promoted: bool = False,
        include_super_admin: bool = False,
        exclude_names: Optional[List[str]] = None,
        exclude_categories: Optional[Iterable[str]] = None,
    ) -> str:
        """
        Build a markdown summary of all platform actions for injection
        into the agent's system prompt.  Grouped by category.

        Args:
            exclude_admin: If True, admin_only actions are skipped from the
                summary (non-admin callers won't see them).
            exclude_promoted: If True, promoted actions are skipped from the
                prompt text. Default False — promoted actions appear in a
                "Direct Tools" section with call-directly instructions.
            include_super_admin: Fail-closed — super_admin_only actions are
                excluded unless this is explicitly True.
            exclude_names: PRD-229 — action names to omit entirely (mode-scoped
                admission, e.g. ask_orchestrator outside execution lanes).
            exclude_categories: PRD-251B US-B106 — categories to omit entirely: a
                feature switched off for the workspace (Socials) is not described.
        """
        self._ensure_initialized()
        return self._format_actions_summary(
            self._core_actions(),
            exclude_admin=exclude_admin,
            exclude_promoted=exclude_promoted,
            include_super_admin=include_super_admin,
            exclude_names=exclude_names,
            exclude_categories=exclude_categories,
        )

    def build_filtered_prompt_summary(
        self,
        action_names: List[str],
        exclude_admin: bool = False,
        exclude_promoted: bool = False,
        include_super_admin: bool = False,
        exclude_names: Optional[List[str]] = None,
        exclude_categories: Optional[Iterable[str]] = None,
    ) -> str:
        """
        Build a markdown summary of only the named subset of platform actions,
        in the same format as build_prompt_summary().

        Intended for callers that have narrowed the action list via semantic
        ranking (PRD-138) and want to inject only the top-K into the prompt.

        Args:
            action_names: Names of actions to include. Names not in the
                registry are silently skipped (no error). An empty list
                yields a summary header with no action lines (does NOT
                fall back to all actions).
            exclude_admin: If True, admin_only actions are skipped.
            exclude_promoted: If True, promoted actions are skipped from
                the prompt text. Default False — promoted actions appear
                in a "Direct Tools" section.
            include_super_admin: Fail-closed — super_admin_only actions are
                excluded even when explicitly named, unless this is True.
        """
        self._ensure_initialized()
        # Preserve registry-membership filtering; unknown names silently skipped.
        # Use a set for O(1) lookup but iterate registry to keep deterministic
        # ordering inside the shared formatter (which sorts by category/name).
        wanted = set(action_names)
        filtered = [a for a in self._actions.values() if a.name in wanted]
        return self._format_actions_summary(
            filtered,
            exclude_admin=exclude_admin,
            exclude_promoted=exclude_promoted,
            include_super_admin=include_super_admin,
            exclude_names=exclude_names,
            exclude_categories=exclude_categories,
        )

    @staticmethod
    def _format_action_line(action: ActionDefinition) -> str:
        props = action.parameters.get("properties", {})
        required = action.parameters.get("required", [])
        param_hints = []
        for pname in props:
            req_marker = " (required)" if pname in required else ""
            param_hints.append(f"`{pname}`{req_marker}")
        param_str = f" — params: {', '.join(param_hints)}" if param_hints else ""
        return f"- `{action.name}`: {action.description}{param_str}"

    @staticmethod
    def _summarised(
        actions: List[ActionDefinition],
        exclude_admin: bool,
        exclude_promoted: bool,
        include_super_admin: bool,
        exclude_names: Optional[List[str]],
        exclude_categories: Optional[Iterable[str]],
    ) -> List[ActionDefinition]:
        """The actions a summary describes: those that can run here (F121/F078), less
        the names blocked (PRD-229), the categories hidden (PRD-251B US-B106: a feature
        switched off for the workspace, such as Socials), the su tier unless asked for
        (PRD-143), and the admin or promoted ones when excluded."""
        blocked, hidden = set(exclude_names or ()), hidden_categories_now(exclude_categories)
        return [
            action
            for action in actions
            if action.built_in_module_id is None
            and action.name not in blocked
            and action.category not in hidden
            and action_is_available(action)
            and (include_super_admin or not action.super_admin_only)
            and not (exclude_admin and action.admin_only)
            and not (exclude_promoted and action.promoted)
        ]

    @staticmethod
    def _format_actions_summary(
        actions: List[ActionDefinition],
        exclude_admin: bool,
        exclude_promoted: bool,
        include_super_admin: bool = False,
        exclude_names: Optional[List[str]] = None,
        exclude_categories: Optional[Iterable[str]] = None,
    ) -> str:
        """
        Render a list of ActionDefinitions as the canonical markdown summary
        used in agent system prompts.  Shared between build_prompt_summary
        and build_filtered_prompt_summary so output format stays identical.

        Fail-closed: super_admin_only actions are skipped unless
        include_super_admin=True is passed explicitly.

        Promoted actions are rendered in a separate section with instructions
        to call them directly by name (they have first-class tool schemas).
        Non-promoted actions are rendered with ``platform_execute`` calling
        instructions.

        PRD-229: ``exclude_names`` drops actions by name entirely (mode-scoped
        admission), mirroring the callable-surface gate. PRD-251B US-B106:
        ``exclude_categories`` drops whole categories the same way.
        """
        promoted_by_cat: Dict[str, List[ActionDefinition]] = {}
        dispatcher_by_cat: Dict[str, List[ActionDefinition]] = {}

        for action in ActionRegistry._summarised(
            actions, exclude_admin, exclude_promoted, include_super_admin, exclude_names, exclude_categories
        ):
            bucket = promoted_by_cat if action.promoted else dispatcher_by_cat
            bucket.setdefault(action.category, []).append(action)

        lines: List[str] = []

        if promoted_by_cat:
            lines.append("\n## Direct Tools\n")
            lines.append(
                "Call these tools directly by name (they have their own "
                "function schemas). Do NOT wrap them in `platform_execute`.\n"
            )
            for category in sorted(promoted_by_cat.keys()):
                lines.append(f"### {category.replace('_', ' ').title()}")
                for action in sorted(promoted_by_cat[category], key=lambda a: a.name):
                    lines.append(ActionRegistry._format_action_line(action))
                lines.append("")

        if dispatcher_by_cat:
            lines.append("\n## Available Platform Actions\n")
            lines.append(
                "Use `platform_execute(action, params)` to call these. "
                "The `action` field must be the exact action name.\n"
            )
            for category in sorted(dispatcher_by_cat.keys()):
                lines.append(f"### {category.replace('_', ' ').title()}")
                for action in sorted(dispatcher_by_cat[category], key=lambda a: a.name):
                    lines.append(ActionRegistry._format_action_line(action))
                lines.append("")

        return "\n".join(lines)


def get_action_registry() -> ActionRegistry:
    """Get or create the global ActionRegistry singleton (thread-safe)."""
    global _registry_instance

    if _registry_instance is not None:
        return _registry_instance

    with _registry_lock:
        if _registry_instance is None:
            _registry_instance = ActionRegistry()

    return _registry_instance


def nothing_changed(action_name: str, *selects: str) -> str:
    """F182 (night 6): the refusal of an update given nothing to change, naming
    what the action can change (its parameters, less ``selects``, the ones that
    pick what it updates). Two update_playbook calls changed nothing and said
    success, "No changes specified", and Auto told the owner the playbook was
    fixed."""
    action = get_action_registry().get(action_name)
    params = ((action.parameters or {}).get("properties") or {}) if action else {}
    changeable = ", ".join(name for name in params if name not in selects)
    return (f"Nothing was changed: the call gave {action_name} nothing to change. "
            f"Pass at least one of: {changeable}.")
