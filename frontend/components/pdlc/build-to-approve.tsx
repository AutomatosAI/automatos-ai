'use client'

/**
 * The build a person says yes to, in plain words, and the way in by hand for engineers who build somewhere else.
 * Shared by the approval card of an automation and by Promote. The codes come from the server (`BuildToApprove`).
 */
import { useId, useState } from 'react'
import { PackageCheck } from 'lucide-react'

import { CopyLine } from '@/components/settings/sections/session-mode/copy-line'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { sayTime } from '@/components/workflow-engine/say'
import type { BuildCodes, FoundBuild } from '@/types/pdlc-build'

const SHORT_COMMIT = 7

/** A button that may hold a long label: it wraps instead of being wider than a phone. */
export const WRAPPING_BUTTON = 'h-auto min-h-[36px] max-w-full whitespace-normal py-1.5'

export function BuildInWords({ appName, build }: { readonly appName: string; readonly build: FoundBuild }) {
  return (
    <div data-testid="build-in-words" className="flex items-start gap-2 text-xs text-foreground">
      <PackageCheck className="mt-0.5 h-4 w-4 shrink-0 text-success" aria-hidden="true" />
      <div className="min-w-0 space-y-0.5">
        <p className="break-words">
          {build.not_released_note ? 'Build of' : 'Signed build of'} <span className="font-semibold">{appName}</span>
          {build.change_title ? <>, from the change “{build.change_title}”</> : null}
        </p>
        <p className="text-muted-foreground">
          {build.built_at ? `${build.not_released_note ? 'Release asked for' : 'Release made'} ${sayTime(build.built_at)} · ` : null}
          Commit <span className="font-mono">{build.commit_sha.slice(0, SHORT_COMMIT)}</span>
        </p>
        {build.not_released_note && <p className="text-warning">{build.not_released_note}</p>}
        {build.newer_build_note && <p className="text-warning">{build.newer_build_note}</p>}
      </div>
    </div>
  )
}

export interface NamedCode {
  readonly name: string
  readonly value: string
}

/** The whole digest and commit, and what else there is to compare or copy. Closed until somebody opens it. */
export function BuildDetails({ build, more = [] }: { readonly build: BuildCodes; readonly more?: readonly NamedCode[] }) {
  return (
    <details className="text-xs" data-testid="build-details">
      <summary className="cursor-pointer text-muted-foreground">Build details</summary>
      <div className="mt-2 space-y-2">
        <div className="space-y-1">
          <p className="font-medium text-foreground">Image digest</p>
          <CopyLine value={build.image_digest} label="Copy the image digest" testId="build-image-digest" />
        </div>
        <div className="space-y-1">
          <p className="font-medium text-foreground">Commit</p>
          <CopyLine value={build.commit_sha} label="Copy the commit" testId="build-commit" />
        </div>
        {more.map(({ name, value }) => (
          <div key={name} className="space-y-1">
            <p className="font-medium text-foreground">{name}</p>
            <CopyLine value={value} label={`Copy: ${name}`} testId={`build-${name.toLowerCase().replace(/ /g, '-')}`} />
          </div>
        ))}
      </div>
    </details>
  )
}

export function NoBuildYet({ reason }: { readonly reason: string | null | undefined }) {
  return (
    <p data-testid="no-build-yet" className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground">
      {reason || 'Automatos has not looked for a signed build of this change yet. Check again to look now.'}
    </p>
  )
}

export function CheckAgain({ checking, disabled = false, onCheckAgain }: {
  readonly checking: boolean
  readonly disabled?: boolean
  readonly onCheckAgain: () => void
}) {
  return (
    // Not `disabled` while it looks: that would drop the keyboard's place.
    <Button
      type="button" size="sm" variant="outline" aria-disabled={checking} aria-busy={checking} disabled={disabled}
      onClick={() => { if (!checking) onCheckAgain() }}
    >
      {checking ? 'Checking…' : 'Check again'}
    </Button>
  )
}

export interface TypedBuild {
  readonly imageDigest: string
  readonly commitSha: string
  readonly sourceRunId: string
  readonly grantId: string
}

interface HandField {
  readonly key: keyof TypedBuild
  readonly label: string
  readonly placeholder: string
}

const BUILD_FIELDS: readonly HandField[] = [
  { key: 'imageDigest', label: 'Image digest', placeholder: 'sha256:…' },
  { key: 'commitSha', label: 'Commit SHA', placeholder: '40-character commit' },
]
const RUN_FIELD = { key: 'sourceRunId', label: 'Source run ID' } as const
const GRANT_FIELD: HandField = { key: 'grantId', label: 'Approval grant ID', placeholder: 'Leave empty to ask for approval' }

export interface BuildByHandProps {
  /** What the build is for: it ends each field's label. */
  readonly of: string
  readonly submitLabel: string
  readonly runRequired: boolean
  readonly withGrant?: boolean
  readonly knownRunId?: string | null
  /** Something is being sent: nothing may change. */
  readonly busy: boolean
  /** It may not be sent now. What was typed stays, and can still be changed. */
  readonly held?: boolean
  readonly onSubmit: (typed: TypedBuild) => void
}

/** Closed until somebody opens it. Nothing typed here changes what the button above it sends. */
export function BuildByHand({ of, submitLabel, runRequired, withGrant = false, knownRunId, busy, held = false, onSubmit }: BuildByHandProps) {
  const [typed, setTyped] = useState<TypedBuild>({ imageDigest: '', commitSha: '', sourceRunId: knownRunId ?? '', grantId: '' })
  const formId = useId()
  const fields: readonly HandField[] = [
    ...BUILD_FIELDS,
    { ...RUN_FIELD, placeholder: runRequired ? 'Run of the change' : 'Run of the change (optional)' },
    ...(withGrant ? [GRANT_FIELD] : []),
  ]
  const clean: TypedBuild = {
    imageDigest: typed.imageDigest.trim(), commitSha: typed.commitSha.trim(),
    sourceRunId: typed.sourceRunId.trim(), grantId: typed.grantId.trim(),
  }
  const complete = Boolean(clean.imageDigest && clean.commitSha && (clean.sourceRunId || !runRequired))
    && (!clean.grantId || /^[1-9]\d*$/.test(clean.grantId))

  return (
    <details className="text-xs" data-testid="build-by-hand">
      <summary className="cursor-pointer text-muted-foreground">Enter the build details by hand</summary>
      <form
        className="mt-2 space-y-2"
        onSubmit={(event) => {
          event.preventDefault()
          if (complete && !busy && !held) onSubmit(clean)
        }}
      >
        <p className="text-muted-foreground">For engineers who build this app somewhere else. The build still has to be a signed one.</p>
        {fields.map((field) => (
          <div key={field.key} className="space-y-1">
            <label htmlFor={`${formId}-${field.key}`} className="block font-medium text-foreground">
              {field.label}
              <span className="sr-only"> for {of}</span>
            </label>
            <Input
              id={`${formId}-${field.key}`}
              className="h-8 font-mono text-xs"
              placeholder={field.placeholder}
              value={typed[field.key]}
              onChange={(event) => setTyped((now) => ({ ...now, [field.key]: event.target.value }))}
              disabled={busy}
            />
          </div>
        ))}
        <Button type="submit" size="sm" variant="outline" className={WRAPPING_BUTTON} disabled={busy || held || !complete}>{submitLabel}</Button>
      </form>
    </details>
  )
}
