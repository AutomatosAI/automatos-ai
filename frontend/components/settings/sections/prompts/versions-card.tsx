'use client'

/**
 * PRD-294 §4.4, §4.8 (US-206) — the opened prompt's versions, newest first, each with its reason from the record.
 * The record's own read failing leaves the versions drawn without reasons; it says so with Retry. Closed, the card
 * says how many versions there are and which is live (PRD-315 1.15). A workspace's own prompt that nobody has changed
 * since versions began to be kept has none, and it says that.
 */
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import type { PromptVersion } from '@/lib/api/system-prompts'

import { NOTHING_CHANGED_YET, RECORD_FAILED, VERSIONS_LINE, VERSIONS_TITLE, versionsSummary } from './copy'
import { changeFor } from './prompt-model'
import { usePromptChanges } from './prompt-queries'
import { FailedLine, QuietLine } from './status-lines'
import { VersionRow } from './version-row'

export interface VersionsCardProps {
  readonly promptId: string
  /** The prompt's slug, for the address of each version's latest test run. */
  readonly slug: string
  readonly versions: readonly PromptVersion[]
  readonly readOnly: boolean
  readonly opening: CardOpening
  readonly onRollBack: (version: PromptVersion) => void
}

export function VersionsCard({ promptId, slug, versions, readOnly, opening, onRollBack }: VersionsCardProps) {
  const changes = usePromptChanges(promptId)
  const record = changes.data ?? []
  return (
    <SettingsCard title={VERSIONS_TITLE} description={VERSIONS_LINE} summary={versionsSummary(versions)} testId="prompt-versions" {...opening}>
      {changes.isError && !changes.data && (
        <div className="py-3"><FailedLine text={RECORD_FAILED} onRetry={() => { void changes.refetch() }} testId="prompt-record-failed" /></div>
      )}
      {versions.length === 0 && <div className="py-3"><QuietLine text={NOTHING_CHANGED_YET} testId="prompt-versions-none" /></div>}
      <ul className="m-0 flex list-none flex-col divide-y divide-border/60 p-0" aria-label={VERSIONS_TITLE}>
        {versions.map((version) => (
          <VersionRow
            key={version.id} promptId={promptId} slug={slug} version={version} readOnly={readOnly} onRollBack={onRollBack}
            change={changeFor(record, version.version_number)}
          />
        ))}
      </ul>
    </SettingsCard>
  )
}
