"""PRD-293 §4.8: the workspace settings the Settings screens save, by their path in ``workspaces.settings``.

Category ``workspace``; a workspace's owners and admins change them (``workspace:manage``). Auto's
own settings are saved by ``PUT /api/workspaces/current/orchestrator`` (``orchestrator.*``), Acting
on its own by ``PUT /api/proactive/settings`` (``proactive.*``), and the Voice and Socials switches
by ``PUT /api/workspaces/current/voice-live`` and ``/current/socials``. None is seeded: a workspace
that stored nothing reads the default. A default that is ``config``'s is the one ``config.py`` holds
when its environment variable is unset.
"""
from __future__ import annotations

from typing import Optional

from core.settings_register.entry import MANAGER, WORKSPACE_CATEGORY, SettingEntry

_PERSONALITY = "orchestrator/consumers/chatbot/personality.py"
_HEARTBEAT_SERVICE = "orchestrator/services/heartbeat_service.py"
_ORCHESTRATOR_SCHEDULE = "orchestrator/services/heartbeats/orchestrator_schedule.py"
_PROACTIVE_LIMITS = "orchestrator/services/proactive/limits.py"
_VOICE_SETTINGS = "orchestrator/modules/voice/live_settings.py"
_SOCIALS_SETTINGS = "orchestrator/modules/socials/settings.py"

_HEARTBEAT_CHECKLIST = "- Check agent health status\n- Review pending webhook failures\n- Summarize today's activity"


def _workspace(
    path: str, section: str, label: str, readers: tuple[str, ...], default: Optional[str],
) -> SettingEntry:
    return SettingEntry(
        category=WORKSPACE_CATEGORY, key=path, section=section, label=label, changed_by=MANAGER,
        readers=readers, default=default,
    )


_AUTO = (
    _workspace("orchestrator.personality_mode", "auto", "Personality", (_PERSONALITY, _HEARTBEAT_SERVICE),
               "friendly"),
    _workspace("orchestrator.communication_style", "auto", "How much Auto writes",
               (_PERSONALITY, _HEARTBEAT_SERVICE), "balanced"),
    _workspace("orchestrator.proactive_level", "auto", "What Auto does with what it finds",
               (_HEARTBEAT_SERVICE, "orchestrator/services/proactive/heartbeat_bridge.py"), "notify"),
    _workspace("orchestrator.thinking_level", "auto", "Thinking",
               (_PERSONALITY, "orchestrator/services/orchestrator_auto_agent.py",
                "orchestrator/modules/agents/factory/agent_factory.py"), "off"),
    _workspace("orchestrator.preferred_channel", "auto", "Where Auto asks its questions",
               ("orchestrator/modules/tools/discovery/handlers_notifications.py",), "in_app"),
    _workspace("orchestrator.harness.mode", "auto", "Weekly review", ("orchestrator/services/harness_mode.py",),
               "report_only"),
)

_HEARTBEAT = (
    _workspace("orchestrator.heartbeat.enabled", "auto", "Heartbeat", (_ORCHESTRATOR_SCHEDULE,), "false"),
    _workspace("orchestrator.heartbeat.interval_minutes", "auto", "Heartbeat: how often (minutes)",
               (_ORCHESTRATOR_SCHEDULE, _HEARTBEAT_SERVICE), "30"),
    _workspace("orchestrator.heartbeat.active_hours_start", "auto", "Heartbeat: active from",
               (_HEARTBEAT_SERVICE,), "08:00"),
    _workspace("orchestrator.heartbeat.active_hours_end", "auto", "Heartbeat: active until",
               (_HEARTBEAT_SERVICE,), "20:00"),
    _workspace("orchestrator.heartbeat.timezone", "auto", "Heartbeat: time zone", (_HEARTBEAT_SERVICE,), "UTC"),
    _workspace("orchestrator.heartbeat.checklist", "auto", "Heartbeat: what to check", (_HEARTBEAT_SERVICE,),
               _HEARTBEAT_CHECKLIST),
)

_ACTING_ON_ITS_OWN = (
    _workspace("proactive.enabled", "auto", "Acting on its own", ("orchestrator/services/proactive/switches.py",),
               "false"),
    _workspace("proactive.caps.max_model_runs_per_day", "auto", "Check-ins a day", (_PROACTIVE_LIMITS,), "48"),
    _workspace("proactive.caps.max_suggestions_per_run", "auto", "Suggestions per check-in",
               (_PROACTIVE_LIMITS,), "3"),
    _workspace("proactive.caps.max_new_per_person_per_day", "auto", "New suggestions per person a day",
               (_PROACTIVE_LIMITS,), "10"),
    _workspace("proactive.caps.max_open_per_person", "auto", "Open suggestions per person",
               (_PROACTIVE_LIMITS,), "20"),
    _workspace("proactive.caps.max_open_per_agent", "auto", "Open suggestions per agent", (_PROACTIVE_LIMITS,), "3"),
    _workspace("proactive.caps.min_interval_minutes", "auto", "Shortest time between check-ins (minutes)",
               (_PROACTIVE_LIMITS,), "30"),
    _workspace("proactive.caps.max_interval_minutes", "auto", "Longest time between check-ins (minutes)",
               (_PROACTIVE_LIMITS,), "1440"),
)

_VOICE_AND_SOCIALS = (
    _workspace("voice_live.enabled", "voice", "Auto Live in this workspace", (_VOICE_SETTINGS,), "false"),
    _workspace("voice_live.monthly_cap_minutes", "voice", "Minutes a month", (_VOICE_SETTINGS,), "100"),
    _workspace("voice_live.retell_voice_id", "voice", "Voice", (_VOICE_SETTINGS,), ""),
    _workspace("socials.enabled", "socials", "Socials in this workspace", (_SOCIALS_SETTINGS,), "true"),
    _workspace("socials.series_approval", "socials", "Series approval", (_SOCIALS_SETTINGS,), "false"),
    _workspace("socials.media_monthly_cap_usd", "socials", "Media spend a month (USD)", (_SOCIALS_SETTINGS,), "30"),
)

WORKSPACE_ENTRIES: tuple[SettingEntry, ...] = (*_AUTO, *_HEARTBEAT, *_ACTING_ON_ITS_OWN, *_VOICE_AND_SOCIALS)

__all__ = ["WORKSPACE_ENTRIES"]
