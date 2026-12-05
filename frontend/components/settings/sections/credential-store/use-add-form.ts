'use client'

/**
 * PRD-293 US-407 — the add form's state and its one request: the type chosen, the name, environment,
 * description and tags, and the type's fields. Create (`POST /api/credentials/`) checks the type, the name and
 * the required fields first and says what is missing in words; a refusal keeps everything typed. The add form
 * is its own action, not part of the section's Save.
 */
import { useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { createCredential, type Credential, type CredentialType } from '@/lib/api/credentials'

import { NAME_REQUIRED, NOT_CREATED_FALLBACK, TYPE_REQUIRED, missingFields } from './copy'
import { isShown, tagsOf } from './credential-model'
import { withOverride } from './field-overrides'

export interface AddValues {
  readonly typeId: string
  readonly name: string
  readonly environment: string
  readonly description: string
  readonly tags: string
  readonly data: Readonly<Record<string, unknown>>
}

const EMPTY: AddValues = { typeId: '', name: '', environment: 'production', description: '', tags: '', data: {} }

function defaultsOf(type: CredentialType | undefined): Record<string, unknown> {
  const fields = type?.schema_definition ?? []
  return Object.fromEntries(fields.filter((field) => field.default !== undefined).map((field) => [field.name, field.default]))
}

export function missingOf(type: CredentialType, data: Readonly<Record<string, unknown>>): string[] {
  return type.schema_definition
    .filter((field) => field.required && isShown(field, data) && !data[field.name])
    .map((field) => withOverride(type.name, field).displayName)
}

function checked(values: AddValues, type: CredentialType | undefined): CredentialType {
  if (!type) throw new DraftRefusal(TYPE_REQUIRED)
  if (values.name.trim() === '') throw new DraftRefusal(NAME_REQUIRED)
  const missing = missingOf(type, values.data)
  if (missing.length > 0) throw new DraftRefusal(missingFields(missing))
  return type
}

export function useAddForm(types: readonly CredentialType[], onCreated: (saved: Credential) => void) {
  const [values, setValues] = useState<AddValues>(EMPTY)
  const save = useInstantSave()
  const type = types.find((candidate) => String(candidate.id) === values.typeId)
  const set = (patch: Partial<AddValues>) => setValues((prev) => ({ ...prev, ...patch }))
  const chooseType = (typeId: string) =>
    set({ typeId, data: defaultsOf(types.find((candidate) => String(candidate.id) === typeId)) })
  const setField = (name: string, next: unknown) => setValues((prev) => ({ ...prev, data: { ...prev.data, [name]: next } }))
  const create = () => save.run(async () => {
    const chosen = checked(values, type)
    const saved = await createCredential({
      name: values.name.trim(), credential_type_id: chosen.id, credential_data: { ...values.data },
      environment: values.environment, description: values.description || undefined, tags: tagsOf(values.tags),
    })
    onCreated(saved)
  }, NOT_CREATED_FALLBACK)
  return { values, type, save, set, chooseType, setField, create }
}
