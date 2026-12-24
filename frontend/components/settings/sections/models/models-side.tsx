'use client'

/**
 * PRD-293 US-405 — the side column of Settings → Models, from facts the section's reads already carry: the model
 * Auto runs on, in one line that links to Default model, the one place to change it here (PRD-315 1.5); how many
 * models this workspace can use and when the lists were last updated (a failed read says so, with Retry); where model
 * calls go; and for the operator, the reset of the install's model settings.
 */
import type { ModelsSummary } from '@/components/settings/models/use-models-summary'
import { lastUpdated, readableTime, usableCount } from '@/components/settings/models/models-summary'
import type { ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { DangerAction } from '@/components/settings/parts/danger-action'
import { rowsReset } from '@/components/settings/parts/rows-reset'
import { SideCard } from '@/components/settings/parts/section-frame'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { WhereCallsGoCard } from '@/components/settings/WhereCallsGoCard'
import { MODELS_DEFAULT_ANCHOR } from '@/lib/settings/models-links'
import {
  AUTO_MODEL_TITLE, DEFAULT_TITLE, FOLLOWS_DEFAULT, LIST_NEVER_UPDATED, RESET_ACTION, RESET_CONFIRM, RESET_CONFIRM_TITLE,
  RESET_NOTE, RESET_TICK, RESET_TITLE, SUMMARY_FAILED, USABLE_TITLE, changeIn, listUpdatedAt, resetIntro, resetLine,
  usableSummary,
} from './copy'
import { MODEL_CATEGORIES, choiceLabel, rowLabel } from './install-rows'
import { SIDE_LINE_CLASS, SIDE_LINK_CLASS } from './side-styles'
import { useAutoModel } from './use-auto-model'
import type { InstallModels } from './use-install-models'

const FACT_CLASS = 'm-0 text-[13.5px] font-medium text-foreground'

function AutoModelFacts() {
  const { route, state } = useAutoModel()
  const value = route ? [choiceLabel(route.provider), route.model_id].filter(Boolean).join(' · ') : FOLLOWS_DEFAULT
  return (
    <SideCard title={AUTO_MODEL_TITLE} testId="models-auto-model">
      <p className={SIDE_LINE_CLASS}>
        {(route || state === 'ready') && <><span className={FACT_CLASS}>{value}</span>. </>}
        <a href={`#${MODELS_DEFAULT_ANCHOR}`} className={SIDE_LINK_CLASS}>{changeIn(DEFAULT_TITLE)}</a>
      </p>
    </SideCard>
  )
}

function UsableFacts({ summary }: { readonly summary: ModelsSummary }) {
  const { answer } = summary
  const when = lastUpdated(answer?.last_synced)
  const count = answer ? usableCount(answer) : null
  return (
    <SideCard title={USABLE_TITLE} testId="models-usable">
      {summary.failed && <LoadFailed message={SUMMARY_FAILED} onRetry={summary.retry} testId="models-usable-failed" />}
      {count && (
        <>
          <p className={FACT_CLASS}>{usableSummary(count.models, count.providers)}</p>
          <p className={SIDE_LINE_CLASS} data-testid="models-last-updated">{when ? listUpdatedAt(readableTime(when)) : LIST_NEVER_UPDATED}</p>
        </>
      )}
    </SideCard>
  )
}

function resetWords(changes: readonly string[]): ConfirmWords {
  return {
    title: RESET_CONFIRM_TITLE, intro: resetIntro(changes.length), changes, note: RESET_NOTE, tickLabel: RESET_TICK,
    confirmLabel: RESET_CONFIRM,
  }
}

function InstallReset({ install }: { readonly install: InstallModels }) {
  const { rows } = install
  if (rows.state !== 'ready') return null
  const changes = MODEL_CATEGORIES.flatMap((category) => rowsReset(rows.rows[category]).map(rowLabel))
  return (
    <DangerAction
      title={RESET_TITLE} description={resetLine(changes.length)} actionLabel={RESET_ACTION}
      confirm={resetWords(changes)} onConfirm={install.resetAll} disabled={changes.length === 0} testId="models-install-reset"
    />
  )
}

export interface ModelsSideProps {
  readonly summary: ModelsSummary
  /** The install's part; null when the person is not the operator. */
  readonly install: InstallModels | null
}

export function ModelsSide({ summary, install }: ModelsSideProps) {
  return (
    <>
      <AutoModelFacts />
      <UsableFacts summary={summary} />
      <WhereCallsGoCard installCards={install !== null} />
      {install && <InstallReset install={install} />}
    </>
  )
}
