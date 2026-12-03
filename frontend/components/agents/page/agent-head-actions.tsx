'use client'

/**
 * PRD-290 §4.2 (US-106) — the head's controls. STUB: each renders nothing until it is built.
 *
 * Both take no props: they sit inside the open agent and read `useAgentPage()` (`agent`, `canEdit`,
 * `status`, `refetch`, `navigate`). The head places them and draws Save itself.
 * - `AgentStatusControl`, beside the name, for a person who may edit: shows the status and offers Active
 *   and Paused (D9). A viewer gets the head's own read-only pill instead, so this is never mounted for one.
 * - `AgentHeadActions`, on the right before Save: Chat (`/chat?agent=<id>`), and Pin to Chat or Unpin from
 *   Chat (hidden for a viewer).
 */
export function AgentStatusControl() {
  return null
}

export function AgentHeadActions() {
  return null
}
