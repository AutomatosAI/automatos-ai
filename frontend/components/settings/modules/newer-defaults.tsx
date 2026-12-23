'use client'

/**
 * PRD-290 US-103 (second box) — a module's newer defaults, for a workspace manager. A newer package never
 * overwrites this workspace's copy of a module's agent or Playbook: the row says a newer default exists, per
 * copy, with the fields that differ (the copy's value beside the default's) and one action, "Replace with the
 * default", which the server answers and audits (`useReplaceModuleDefault`).
 */
import { Button } from '@/components/ui/button'
import { useReplaceModuleDefault } from '@/hooks/use-modules'
import {
  COMPARE_CURRENT,
  COMPARE_DEFAULT,
  ONLY_VERSION_DIFFERS,
  REPLACE_DEFAULT,
  newerDefaultSentence,
} from '@/lib/modules/labels'
import type { ModuleDefaultField, ModuleNewerDefault, ModuleRow } from '@/lib/modules/types'

/** A field's value as text: a string as it is, nothing as an em dash, anything else as indented JSON. */
export function shownValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—'
  if (typeof value === 'string') return value
  return JSON.stringify(value, null, 2)
}

function FieldComparison({ change }: { change: ModuleDefaultField }) {
  return (
    <div className="space-y-1" data-field={change.field}>
      <p className="font-mono text-xs text-foreground">{change.field}</p>
      <div className="grid gap-2 sm:grid-cols-2">
        {[
          [COMPARE_CURRENT, change.current],
          [COMPARE_DEFAULT, change.default],
        ].map(([label, value]) => (
          <div key={String(label)} className="min-w-0 rounded-md border border-border/50 p-2">
            <p className="text-xs text-muted-foreground">{String(label)}</p>
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words text-xs">{shownValue(value)}</pre>
          </div>
        ))}
      </div>
    </div>
  )
}

function NewerDefaultItem({ moduleId, newer }: { moduleId: string; newer: ModuleNewerDefault }) {
  const replace = useReplaceModuleDefault()
  const run = () => replace.mutate({ moduleId, kind: newer.kind, key: newer.key })
  return (
    <li className="space-y-2" data-testid={`module-newer-default-${newer.key}`}>
      <p className="text-xs text-muted-foreground">{newerDefaultSentence(newer)}</p>
      {newer.fields.length === 0 ? (
        <p className="text-xs text-muted-foreground">{ONLY_VERSION_DIFFERS}</p>
      ) : (
        newer.fields.map((change) => <FieldComparison key={change.field} change={change} />)
      )}
      <Button size="sm" variant="outline" onClick={run} disabled={replace.isLoading}>
        {REPLACE_DEFAULT}
      </Button>
    </li>
  )
}

export function NewerDefaults({ row }: { row: ModuleRow }) {
  const newer = row.newer_defaults ?? []
  if (newer.length === 0) return null
  return (
    <ul className="space-y-3 border-t border-border/50 pt-3" data-testid="module-newer-defaults">
      {newer.map((item) => (
        <NewerDefaultItem key={`${item.kind}:${item.key}`} moduleId={row.id} newer={item} />
      ))}
    </ul>
  )
}
