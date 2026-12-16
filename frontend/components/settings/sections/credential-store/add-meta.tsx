'use client'

/** PRD-293 US-407 — the add form's own rows: the type, the name, the environment, the description and the tags. */
import { useMemo, useState } from 'react'

import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CredentialType } from '@/lib/api/credentials'

import {
  DESCRIPTION_LABEL, ENVIRONMENTS, ENVIRONMENT_LABEL, NAME_LABEL, TAGS_HELP, TAGS_LABEL, TYPE_LABEL, TYPE_PLACEHOLDER,
} from './copy'
import { SELECT_CLASS } from './credential-filters'
import { TextRow } from './field-row'
import type { useAddForm } from './use-add-form'

const WIDTH = 'w-[17rem] max-w-full'

function typeLabel(type: CredentialType, duplicateNames: ReadonlySet<string>): string {
  return duplicateNames.has(type.display_name) ? `${type.display_name} (${type.name})` : type.display_name
}

export function AddMeta({ form, types }: { readonly form: ReturnType<typeof useAddForm>; readonly types: readonly CredentialType[] }) {
  const { values, set } = form
  const [typeFilter, setTypeFilter] = useState('')
  const duplicateNames = useMemo(() => {
    const counts = new Map<string, number>()
    for (const t of types) counts.set(t.display_name, (counts.get(t.display_name) ?? 0) + 1)
    return new Set(Array.from(counts.entries()).filter(([, c]) => c > 1).map(([name]) => name))
  }, [types])
  const filteredTypes = useMemo(() => {
    const q = typeFilter.trim().toLowerCase()
    if (!q) return types
    return types.filter(
      (t) =>
        String(t.id) === values.typeId ||
        t.display_name.toLowerCase().includes(q) ||
        t.name.toLowerCase().includes(q) ||
        (t.category ?? '').toLowerCase().includes(q),
    )
  }, [types, typeFilter, values.typeId])

  return (
    <>
      <SettingRow
        label={`${TYPE_LABEL} *`} testId="credential-add-type"
        control={({ controlId }) => (
          <div className={`flex flex-col gap-1.5 ${WIDTH}`}>
            {types.length > 15 && (
              <input
                type="search"
                aria-label="Filter credential types"
                value={typeFilter}
                onChange={(event) => setTypeFilter(event.target.value)}
                placeholder="Filter types (e.g. telemetry, bearer, aws)…"
                className="h-8 w-full rounded-md border border-input bg-background px-2.5 text-[12px] text-foreground placeholder:text-muted-foreground"
              />
            )}
            <select id={controlId} value={values.typeId} onChange={(event) => form.chooseType(event.target.value)} className={`${SELECT_CLASS} w-full`}>
              <option value="" disabled>{TYPE_PLACEHOLDER}</option>
              {filteredTypes.map((type) => (
                <option key={type.id} value={String(type.id)}>{typeLabel(type, duplicateNames)}</option>
              ))}
            </select>
            {typeFilter.trim() !== '' && filteredTypes.length === 0 && (
              <p role="status" aria-live="polite" className="m-0 text-[11px] text-muted-foreground">
                No credential types match &ldquo;{typeFilter.trim()}&rdquo;.
              </p>
            )}
          </div>
        )}
      />
      <TextRow label={`${NAME_LABEL} *`} value={values.name} onChange={(name) => set({ name })} readOnly={false} testId="credential-add-name" />
      <SettingRow
        label={ENVIRONMENT_LABEL} testId="credential-add-environment"
        control={({ controlId }) => (
          <select id={controlId} value={values.environment} onChange={(event) => set({ environment: event.target.value })} className={`${SELECT_CLASS} ${WIDTH}`}>
            {ENVIRONMENTS.map((env) => <option key={env.value} value={env.value}>{env.label}</option>)}
          </select>
        )}
      />
      <TextRow label={DESCRIPTION_LABEL} value={values.description} onChange={(description) => set({ description })} readOnly={false} testId="credential-add-description" />
      <TextRow label={TAGS_LABEL} help={TAGS_HELP} value={values.tags} onChange={(tags) => set({ tags })} readOnly={false} testId="credential-add-tags" />
    </>
  )
}
