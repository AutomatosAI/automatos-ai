'use client'

/**
 * PRD-293 US-410 — Settings → Blocked actions (Platform, the operator's): the install's list of connected-app
 * actions no agent, Playbook or API call may take (PRD-251 S0.6, D16), edited and saved with the section's one
 * Save; beside it, what is blocked against the built-in list, and "Reset this section". The guardrail itself
 * does not change (PRD-293 §6): the same row, the same requests, the same checks before a save.
 *
 * Before the first read: the loading shape; a failed read: the failed card with Retry and no form. A row not yet
 * seeded says so, with no form and nothing to save.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { BlockedActionsSide } from './blocked-actions-side'
import { LIST_TITLE, NOT_SEEDED } from './copy'
import { BLOCKED_LIST_AREA, DenyListCard } from './deny-list-card'
import { useBlockedActionsRead } from './use-blocked-actions-read'

const BLOCKED_AREAS: readonly DraftArea[] = [{ id: BLOCKED_LIST_AREA, label: LIST_TITLE }]
const LOADING_CARDS: LoadingCards = { main: 1, side: 2 }

function NotSeeded() {
  return (
    <SettingsCard alwaysOpen title={LIST_TITLE} testId="blocked-not-seeded">
      <p className="m-0 py-4 text-[13px] text-muted-foreground">{NOT_SEEDED}</p>
    </SettingsCard>
  )
}

export function BlockedActionsSection({ readOnly }: SectionBodyProps) {
  const list = useBlockedActionsRead()
  const { row } = list
  const ready = list.read.state === 'ready'
  const main = !ready ? null : row
    ? (
      <DenyListCard stored={row.value} setHere={row.source === 'here'} readOnly={readOnly} reread={list.reread} onSave={list.save} />
    )
    : <NotSeeded />
  const side = ready && row
    ? (
      <BlockedActionsSide
        stored={row.value} builtIn={row.default_value} setAt={row.set_at} setBy={row.set_by_name}
        readOnly={readOnly} onReset={list.reset}
      />
    )
    : null
  return (
    <SectionFrame
      section="blocked-actions" areas={BLOCKED_AREAS} readOnly={readOnly} read={list.read}
      loadingCards={LOADING_CARDS} main={main} side={side}
    />
  )
}
