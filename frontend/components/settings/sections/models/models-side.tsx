'use client'

/**
 * PRD-293 US-405 — the side column of Settings → Models, from facts the section's reads already carry: the model
 * Auto runs on, with a link to Auto's section; how many models this workspace can use and when the lists were
 * last updated (a failed read says so, with Retry); where model calls go; and for the operator, the reset of the install's model settings.
 */
import Link from 'next/link'

import type { ModelsSummary } from '@/components/settings/models/use-models-summary'
import { lastUpdated, readableTime, usableCount } from '@/components/settings/models/models-summary'
import type { ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { DangerAction } from '@/components/settings/parts/danger-action'
import { SideCard } from '@/components/settings/parts/section-frame'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { WhereCallsGoCard } from '@/components/settings/WhereCallsGoCard'
import { settingsSectionHref } from '@/lib/settings/sections'
import {
  AUTO_MODEL_TITLE, CHANGE_ON_AUTO, FOLLOWS_DEFAULT, LIST_NEVER_UPDATED, MODEL_FACT, PROVIDER_FACT, RESET_ACTION,
  RESET_CONFIRM, RESET_CONFIRM_TITLE, RESET_NOTE, RESET_TICK, RESET_TITLE, SUMMARY_FAILED, USABLE_TITLE, listUpdatedAt,
  resetIntro, resetLine, usableSummary,
} from './copy'
import { MODEL_CATEGORIES, rowLabel, rowsReset } from './install-rows'
import { useAutoModel } from './use-auto-model'
import type { InstallModels } from './use-install-models'

const LINE_CLASS = 'm-0 text-[13px] leading-normal text-muted-foreground'
const FACT_CLASS = 'm-0 text-[13.5px] font-medium text-foreground'

function AutoModelFacts() {
  const model = useAutoModel()
  const route = model.route
  return (
    <SideCard title={AUTO_MODEL_TITLE} testId="models-auto-model">
      {route ? (
        <>
          <p className={LINE_CLASS}>{PROVIDER_FACT}: <span className={FACT_CLASS}>{route.provider}</span></p>
          <p className={LINE_CLASS}>{MODEL_FACT}: <span className={FACT_CLASS}>{route.model_id}</span></p>
        </>
      ) : model.state === 'ready' && <p className={LINE_CLASS}>{FOLLOWS_DEFAULT}</p>}
      <Link href={settingsSectionHref('auto')} className="text-[13px] font-medium text-primary underline-offset-2 hover:underline">
        {CHANGE_ON_AUTO}
      </Link>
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
          <p className={LINE_CLASS} data-testid="models-last-updated">{when ? listUpdatedAt(readableTime(when)) : LIST_NEVER_UPDATED}</p>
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
      <WhereCallsGoCard />
      {install && <InstallReset install={install} />}
    </>
  )
}
