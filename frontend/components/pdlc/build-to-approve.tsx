'use client'

/**
 * The build a person says yes to, in plain words, and the way in by hand for engineers who build somewhere else.
 * Shared by the approval card of an automation and by Promote. The codes come from the server (`BuildToApprove`).
 */
import { useId, useState } from 'react'
import { PackageCheck } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { sayTime } from '@/components/workflow-engine/say'
import type { FoundBuild } from '@/types/pdlc-build'

const SHORT_COMMIT = 7

export function BuildInWords({ appName, build }: { readonly appName: string; readonly build: FoundBuild }) {
  return (
    <div data-testid="build-in-words" className="flex items-start gap-2 text-xs text-foreground">
      <PackageCheck className="mt-0.5 h-4 w-4 shrink-0 text-success" aria-hidden="true" />
      <div className="min-w-0 space-y-0.5">
        <p className="break-words">
          Signed build of <span className="font-semibold">{appName}</span>
          {build.change_title ? <>, from the change “{build.change_title}”</> : null}
        </p>
        <p className="text-muted-foreground">
          {build.built_at ? `Release made ${sayTime(build.built_at)} · ` : null}
          Commit{' '}
          <span className="font-mono" title={`${build.commit_sha} · ${build.image_digest}`}>
            {build.commit_sha.slice(0, SHORT_COMMIT)}
          </span>
        </p>
        {build.newer_build_skipped && (
          <p className="text-warning">There is a newer build, but it is not offered. {build.newer_build_skipped}</p>
        )}
      </div>
    </div>
  )
}

export function NoBuildYet({
  reason,
  onCheckAgain,
  checking = false,
}: {
  readonly reason: string | null | undefined
  readonly onCheckAgain: () => void
  readonly checking?: boolean
}) {
  return (
    <div data-testid="no-build-yet" className="space-y-2 rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground">
      <p>{reason || 'Automatos has not looked for a signed build of this change yet. Check again to look now.'}</p>
      <Button type="button" size="sm" variant="outline" disabled={checking} onClick={onCheckAgain}>
        {checking ? 'Checking…' : 'Check again'}
      </Button>
    </div>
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
  readonly disabled: boolean
  readonly onSubmit: (typed: TypedBuild) => void
}

/** Closed until somebody opens it. Nothing typed here changes what the button above it sends. */
export function BuildByHand({ of, submitLabel, runRequired, withGrant = false, knownRunId, disabled, onSubmit }: BuildByHandProps) {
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
          if (complete) onSubmit(clean)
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
              disabled={disabled}
            />
          </div>
        ))}
        <Button type="submit" size="sm" variant="outline" disabled={disabled || !complete}>{submitLabel}</Button>
      </form>
    </details>
  )
}
