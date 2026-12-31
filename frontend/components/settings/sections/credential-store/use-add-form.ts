'use client'

/**
 * PRD-293 US-407 — the add form's state and its one request: the type chosen, the name, environment,
 * description and tags, and the type's fields. Create (`POST /api/credentials/`, under step-up) checks the type, the name and
 * the required fields first and says what is missing in words; a refusal keeps everything typed. The add form
 * is its own action, not part of the section's Save.
 */
import { useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import type { Credential, CredentialSourceKind, CredentialType } from '@/lib/api/credentials'

import { NAME_REQUIRED, NOT_CREATED_FALLBACK, TYPE_REQUIRED, missingFields } from './copy'
import { isShown, plainFields, tagsOf } from './credential-model'
import { useCredentialRequests } from '@/components/shared/credentials/use-credential-requests'
import { EMPTY_EXTERNAL, type ExternalSourceDraft } from './external-source-fields'
import { withOverride } from './field-overrides'

export interface AddValues {
  readonly typeId: string
  readonly name: string
  readonly sourceKind: CredentialSourceKind
  readonly environment: string
  readonly description: string
  readonly tags: string
  readonly data: Readonly<Record<string, unknown>>
  readonly external: ExternalSourceDraft
}

const EMPTY: AddValues = {
  typeId: '',
  name: '',
  sourceKind: 'internal_encrypted',
  environment: 'production',
  description: '',
  tags: '',
  data: {},
  external: EMPTY_EXTERNAL,
}

function defaultsOf(type: CredentialType | undefined): Record<string, unknown> {
  const fields = type?.schema_definition ?? []
  return Object.fromEntries(fields.filter((field) => field.default !== undefined).map((field) => [field.name, field.default]))
}

function isFieldRequired(typeName: string, fieldName: string, schemaRequired: boolean | undefined, data: Readonly<Record<string, unknown>>): boolean {
  if (typeName === 'shopifyAccessTokenApi' && fieldName === 'appSecretKey') {
    const token = String(data.accessToken ?? '').trim()
    return token !== '' && !token.startsWith('shpat_')
  }
  return Boolean(schemaRequired)
}

export function missingOf(type: CredentialType, data: Readonly<Record<string, unknown>>): string[] {
  return type.schema_definition
    .filter((field) => isFieldRequired(type.name, field.name, field.required, data) && isShown(field, data) && !data[field.name])
    .map((field) => withOverride(type.name, field).displayName)
}

function checked(values: AddValues, type: CredentialType | undefined): CredentialType {
  if (!type) throw new DraftRefusal(TYPE_REQUIRED)
  if (values.name.trim() === '') throw new DraftRefusal(NAME_REQUIRED)
  if (values.sourceKind === 'internal_encrypted') {
    const missing = missingOf(type, values.data)
    if (missing.length > 0) throw new DraftRefusal(missingFields(missing))
  } else if (values.sourceKind === 'aws_secrets_manager') {
    if (!values.external.secretArn.trim()) throw new DraftRefusal('Enter the AWS Secrets Manager Secret ARN.')
  } else if (values.sourceKind === 'azure_key_vault') {
    if (!values.external.vaultUrl.trim() || !values.external.secretName.trim()) {
      throw new DraftRefusal('Enter both the Azure Key Vault URL and Secret Name.')
    }
  }
  return type
}

function buildExternalConfig(values: AddValues, type: CredentialType): Record<string, unknown> {
  const plainNames = new Set(plainFields(type.schema_definition).map((f) => f.name))
  const plain: Record<string, string> = {}
  for (const [k, v] of Object.entries(values.data)) {
    if (plainNames.has(k) && v !== undefined && v !== null && String(v).trim() !== '') {
      plain[k] = String(v)
    }
  }
  const base: Record<string, unknown> = { plain_fields: plain }
  if (values.external.jsonKey.trim()) base.json_key = values.external.jsonKey.trim()
  if (values.sourceKind === 'aws_secrets_manager') {
    base.secret_arn = values.external.secretArn.trim()
    if (values.external.region.trim()) base.region = values.external.region.trim()
    if (values.external.roleArn.trim()) base.role_arn = values.external.roleArn.trim()
    if (values.external.versionStage.trim()) base.version_stage = values.external.versionStage.trim()
  } else {
    base.vault_url = values.external.vaultUrl.trim()
    base.secret_name = values.external.secretName.trim()
    if (values.external.secretVersion.trim()) base.secret_version = values.external.secretVersion.trim()
  }
  return base
}

function initialValuesOf(types: readonly CredentialType[], initialTypeName?: string | null): AddValues {
  const cleaned = (initialTypeName || '').trim()
  if (!cleaned) return EMPTY
  const match = types.find((candidate) => candidate.name === cleaned)
  if (!match) return EMPTY
  return { ...EMPTY, typeId: String(match.id), data: defaultsOf(match) }
}

export function useAddForm(
  types: readonly CredentialType[],
  onCreated: (saved: Credential) => void,
  initialTypeName?: string | null,
) {
  const [values, setValues] = useState<AddValues>(() => initialValuesOf(types, initialTypeName))
  const save = useInstantSave()
  const requests = useCredentialRequests()
  const type = types.find((candidate) => String(candidate.id) === values.typeId)
  const set = (patch: Partial<AddValues>) => setValues((prev) => ({ ...prev, ...patch }))
  const setExternal = (patch: Partial<ExternalSourceDraft>) =>
    setValues((prev) => ({ ...prev, external: { ...prev.external, ...patch } }))
  const chooseType = (typeId: string) =>
    set({ typeId, data: defaultsOf(types.find((candidate) => String(candidate.id) === typeId)) })
  const setField = (name: string, next: unknown) => setValues((prev) => ({ ...prev, data: { ...prev.data, [name]: next } }))
  const create = () => save.run(async () => {
    const chosen = checked(values, type)
    const payload = values.sourceKind === 'internal_encrypted'
      ? {
          name: values.name.trim(),
          credential_type_id: chosen.id,
          source_kind: 'internal_encrypted' as const,
          credential_data: { ...values.data },
          environment: values.environment,
          description: values.description || undefined,
          tags: tagsOf(values.tags),
        }
      : {
          name: values.name.trim(),
          credential_type_id: chosen.id,
          source_kind: values.sourceKind,
          external_source_config: buildExternalConfig(values, chosen),
          environment: values.environment,
          description: values.description || undefined,
          tags: tagsOf(values.tags),
        }
    const saved = await requests.create(payload)
    onCreated(saved)
  }, NOT_CREATED_FALLBACK)
  return { values, type, save, set, setExternal, chooseType, setField, create }
}
