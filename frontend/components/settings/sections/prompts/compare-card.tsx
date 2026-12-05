'use client'

/**
 * PRD-294 §4.4, §4.8 (US-207) — Compare: any two versions side by side, from the server's line diff. It starts on
 * the live version against the newest draft (or, with no draft, the version before the live one); either side can
 * be changed. The left side strikes through the lines only it has, the right side underlines the lines only it has.
 */
import { useState } from 'react'

import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { PromptVersion } from '@/lib/api/system-prompts'

import { COMPARE_FAILED, COMPARE_FROM, COMPARE_LINE, COMPARE_TITLE, COMPARE_TO, NO_DIFFERENCE, versionOption } from './copy'
import { DiffColumns } from './diff-columns'
import { liveVersion, newestDraft, refusalSentence } from './prompt-model'
import { useComparison } from './prompt-queries'
import { FailedLine } from './status-lines'

const SELECT_CLASS = 'h-9 rounded-md border border-input bg-background px-3 text-sm text-foreground'

/** The live version against the newest draft; without one of them, the two newest versions. */
function defaultPair(versions: readonly PromptVersion[]): [string, string] {
  const live = liveVersion(versions)
  const draft = newestDraft(versions)
  if (live && draft) return [live.id, draft.id]
  return [versions[1]?.id ?? '', versions[0]?.id ?? '']
}

function VersionSelect({ label, value, versions, onChange }: {
  readonly label: string
  readonly value: string
  readonly versions: readonly PromptVersion[]
  readonly onChange: (id: string) => void
}) {
  return (
    <label className="flex items-center gap-2 text-[13px] text-muted-foreground">
      {label}
      <select aria-label={label} value={value} onChange={(event) => onChange(event.target.value)} className={SELECT_CLASS}>
        {versions.map((version) => <option key={version.id} value={version.id}>{versionOption(version)}</option>)}
      </select>
    </label>
  )
}

export function CompareCard({ promptId, versions }: { readonly promptId: string; readonly versions: readonly PromptVersion[] }) {
  const [initialBase, initialOther] = defaultPair(versions)
  const [base, setBase] = useState(initialBase)
  const [other, setOther] = useState(initialOther)
  const comparison = useComparison(promptId, base, other)
  const lines = comparison.data?.lines ?? []
  const same = comparison.data !== undefined && lines.every((line) => line.kind === 'same')
  return (
    <SettingsCard alwaysOpen title={COMPARE_TITLE} description={COMPARE_LINE} testId="prompt-compare">
      <div className="flex flex-col gap-3 py-3">
        <div className="flex flex-wrap gap-4">
          <VersionSelect label={COMPARE_FROM} value={base} versions={versions} onChange={setBase} />
          <VersionSelect label={COMPARE_TO} value={other} versions={versions} onChange={setOther} />
        </div>
        {comparison.isError && (
          <FailedLine text={refusalSentence(comparison.error) ?? COMPARE_FAILED} onRetry={() => { void comparison.refetch() }} testId="prompt-compare-failed" />
        )}
        {same && <p className="m-0 text-[13px] text-muted-foreground">{NO_DIFFERENCE}</p>}
        {comparison.data && !same && <DiffColumns comparison={comparison.data} />}
      </div>
    </SettingsCard>
  )
}
