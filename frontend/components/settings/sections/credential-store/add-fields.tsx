'use client'

/**
 * PRD-293 US-407 — the add form's fields: the type's own fields as the schema defines them. A new secret is typed
 * into an empty password box, with nothing prefilled; once created it is only ever Set or Not set.
 */
import { Input } from '@/components/ui/input'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CredentialType } from '@/lib/api/credentials'

import { isShown, isSecretField } from './credential-model'
import { withOverride } from './field-overrides'
import { FieldRow } from './field-row'

export interface AddFieldsProps {
  readonly type: CredentialType
  readonly data: Readonly<Record<string, unknown>>
  readonly onChange: (name: string, next: unknown) => void
}

export function AddFields({ type, data, onChange }: AddFieldsProps) {
  const fields = type.schema_definition.filter((field) => field.type !== 'hidden').map((field) => withOverride(type.name, field))
  return (
    <>
      {fields.filter((field) => isShown(field, data)).map((field) => (
        isSecretField(field) ? (
          <SettingRow
            key={field.name} label={field.required ? `${field.displayName} *` : field.displayName} help={field.description}
            testId={`credential-field-${field.name}`}
            control={({ controlId }) => (
              <Input
                id={controlId} type="password" autoComplete="new-password" spellCheck={false} value={String(data[field.name] ?? '')}
                placeholder={field.placeholder} onChange={(event) => onChange(field.name, event.target.value)} className="w-[17rem] max-w-full"
              />
            )}
          />
        ) : (
          <FieldRow key={field.name} field={field} value={data[field.name]} readOnly={false} onChange={(next) => onChange(field.name, next)} />
        )
      ))}
    </>
  )
}
