'use client'

/**
 * PRD-290 §4.6 (US-107) — the New agent form, in place of the tabs at `/agents/new`. STUB until it is built.
 *
 * It sits inside the page's `DraftProvider` and `LeaveGuard` (so `useDraftPart` and `useLeaveNavigate`
 * work), but outside any open agent: `useAgentPage()` and `useSettingsDraft()` are not available here.
 */
export interface NewAgentFormProps {
  /** False for a workspace viewer, who may not create an agent. */
  readonly canEdit: boolean
}

export function NewAgentForm({ canEdit }: NewAgentFormProps) {
  return <div data-testid="new-agent-form" data-can-edit={String(canEdit)}>New agent</div>
}
