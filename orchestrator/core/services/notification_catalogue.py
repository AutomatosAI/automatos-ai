"""PRD-293 US-113 (D16): the events a person can choose a destination for, in groups, and the destinations.

One list. Every event the dispatcher accepts (``notification_dispatcher.VALID_EVENT_TYPES``) is here once, in
one group, except the events that are only ever a phone's push switch (``services.push.preferences.
PUSH_ROW_ONLY_EVENTS``: the daily digest and a room mention), which have no delivery of their own to choose.
``GET /api/notification-preferences/events`` serves it and Settings → Notifications draws it, so the screen
cannot offer a different set from the one the dispatcher delivers.

Each event has a scope, from how it is raised:

* ``workspace``: every caller dispatches it for the workspace, with no person, so the dispatcher reads only the
  workspace's rows (``user_id IS NULL``) for it. Where it goes is the workspace's choice, set by an owner or
  admin (``workspace:manage``).
* ``person``: at least one caller dispatches it to one person, so that person's own rows apply. Each person
  sets their own.

"Heartbeat complete" is a workspace event: heartbeat reports go where the workspace sends it (D31).

Pure: no DB, no config, no logging.
"""

from __future__ import annotations

from dataclasses import dataclass

from channels.capabilities import CHANNEL_CAPABILITIES

WORKSPACE = "workspace"
PERSON = "person"


@dataclass(frozen=True)
class CatalogueEvent:
    """One event that can be sent somewhere, in plain words, and whose choice it is (``scope``)."""

    event_type: str
    label: str
    description: str
    scope: str


@dataclass(frozen=True)
class CatalogueGroup:
    """The events of one kind, under one plain heading."""

    id: str
    label: str
    events: tuple[CatalogueEvent, ...]


@dataclass(frozen=True)
class CatalogueDestination:
    """Where an event can go; ``outside`` when it leaves Automatos through a connected channel."""

    value: str
    label: str
    outside: bool


def _ws(event_type: str, label: str, description: str) -> CatalogueEvent:
    """An event raised for the whole workspace, with no person."""
    return CatalogueEvent(event_type=event_type, label=label, description=description, scope=WORKSPACE)


def _own(event_type: str, label: str, description: str) -> CatalogueEvent:
    """An event raised to one person."""
    return CatalogueEvent(event_type=event_type, label=label, description=description, scope=PERSON)


EVENT_GROUPS: tuple[CatalogueGroup, ...] = (
    CatalogueGroup("tasks", "Tasks and approvals", (
        _ws("task_complete", "Task complete", "A task on the board was marked complete."),
        _ws("task_failed", "Task failed", "A task on the board failed."),
        _ws("task_sla_breach", "Task overdue", "A task went past the time it was due."),
        # The watcher asks the watch's creator; the board's, a tool's and a post's approvals go to the workspace.
        _own("approval_pending", "Approval needed", "An agent is waiting for someone to approve a step."),
        _ws("question_pending", "Question for you", "An agent asked a question and waits for the answer."),
        _ws("review_pending", "Ready for review", "A task is waiting in Review."),
    )),
    CatalogueGroup("auto", "Auto and agents", (
        _ws("heartbeat_complete", "Heartbeat complete",
            "Auto or an agent finished a heartbeat. Heartbeat reports go here."),
        _ws("report_submitted", "Report submitted", "An agent submitted a report."),
        _ws("agent_error", "Agent error", "An agent raised an error."),
        _ws("trigger_fired", "Trigger fired", "A connected app's trigger fired."),
        _own("auto_message", "Auto messaged you", "Auto posted in your chat without being asked."),
        _own("suggestion_ready", "Suggestion ready", "Auto suggested something for today."),
    )),
    CatalogueGroup("missions", "Missions", (
        _own("mission_plan_ready", "Mission plan ready", "A Mission's plan is ready to look at."),
        _own("mission_step_complete", "Mission step complete", "One step of a Mission finished. Often frequent."),
        _own("mission_complete", "Mission complete", "A Mission finished."),
        _own("mission_failed", "Mission failed", "A Mission stopped with a failure."),
        _own("mission_budget_paused", "Mission paused by its budget", "A Mission reached its budget and paused."),
    )),
    CatalogueGroup("playbooks", "Playbooks", (
        _ws("playbook_step_complete", "Playbook step complete", "One step of a Playbook finished. Often frequent."),
        _ws("playbook_complete", "Playbook complete", "A Playbook run finished."),
        _ws("playbook_failed", "Playbook failed", "A Playbook run failed."),
        _ws("playbook_benched", "Playbook held back", "A scheduled Playbook was held back after repeated failures."),
        _ws("playbook_schedule_skipped", "Scheduled run skipped", "A scheduled Playbook run did not start."),
        _ws("scheduled_work_unpaid", "Scheduled work not running",
            "Timers are skipped because nothing can pay for them."),
    )),
    CatalogueGroup("socials", "Social posts", (
        _ws("social_post_published", "Post published", "A social post went out."),
        _ws("social_post_failed", "Post failed", "A social post could not be published."),
        _ws("social_post_missed", "Post missed", "A social post missed its time."),
    )),
    CatalogueGroup("billing", "Billing and credits", (
        _ws("credits_low", "Credits running low", "The workspace's credits are running low."),
        _ws("credits_exhausted", "Credits used up", "The workspace's credits have run out."),
        _ws("credit_restored", "Credit back", "The AI provider's account has credit again."),
        _own("spending_limit", "Spending limit", "The workspace's spending limit is close, or reached."),
        _ws("billing_payment_failed", "Payment failed", "A subscription payment failed."),
        _ws("billing_subscription_ended", "Plan ended", "A paid plan ended."),
        _ws("billing_business_offered", "Business plan offered", "The workspace was offered the Business plan."),
    )),
    CatalogueGroup("watcher", "Watcher", (
        _own("watch_verdict", "Watcher verdict", "The watcher judged a run."),
        _own("watch_action", "Watcher action", "The watcher took a corrective step."),
        _own("watch_escalation", "Watcher escalation", "The watcher asked a person to step in."),
        _own("dashboard_alert_fired", "Dashboard alert fired", "A live dashboard threshold alert fired."),
        _own("dashboard_feed_stopped", "Dashboard feed stopped",
             "A dashboard's feed failed too many times in a row, so its timer stopped running it."),
    )),
    CatalogueGroup("apps", "Apps, models and reports", (
        _ws("app_sign_in_expired", "App sign-in ended", "A connected app's sign-in ended and needs renewing."),
        _own("model_stopped_working", "Model stopped working", "A key or a model in use stopped working."),
        _own("content_reported", "Content reported", "A member reported a message or a Deliverable."),
    )),
)

DESTINATIONS: tuple[CatalogueDestination, ...] = (
    CatalogueDestination("in_app", "In-app", outside=False),
    *(
        CatalogueDestination(cap.platform, cap.label, outside=True)
        for cap in CHANNEL_CAPABILITIES.values()
        if cap.supports_notifications
    ),
    CatalogueDestination("silent", "Silent", outside=False),
)

# The destinations that leave Automatos through a workspace channel of that platform.
OUTSIDE_DESTINATIONS: frozenset[str] = frozenset(d.value for d in DESTINATIONS if d.outside)

# Every event the screen offers, in the order it draws them.
CATALOGUE_EVENT_TYPES: tuple[str, ...] = tuple(
    event.event_type for group in EVENT_GROUPS for event in group.events
)

# The events whose destination is the workspace's choice (an owner's or admin's), not each person's.
WORKSPACE_EVENT_TYPES: frozenset[str] = frozenset(
    event.event_type for group in EVENT_GROUPS for event in group.events if event.scope == WORKSPACE
)


__all__ = [
    "CATALOGUE_EVENT_TYPES",
    "DESTINATIONS",
    "EVENT_GROUPS",
    "OUTSIDE_DESTINATIONS",
    "PERSON",
    "WORKSPACE",
    "WORKSPACE_EVENT_TYPES",
    "CatalogueDestination",
    "CatalogueEvent",
    "CatalogueGroup",
]
