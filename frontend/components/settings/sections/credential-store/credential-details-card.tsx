'use client'

/**
 * PRD-293 US-407 — the Details card of an opened credential: name, description, tags, the fixed type and
 * environment, and every non-secret field of its type. All of it is saved with the section's Save. A secret is
 * not here: see the Secrets card.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'

import {
  DESCRIPTION_LABEL, DETAILS_LINE, DETAILS_TITLE, ENVIRONMENT_HELP, ENVIRONMENT_LABEL, NAME_LABEL, TAGS_HELP, TAGS_LABEL, TYPE_LABEL,
} from './copy'
import { isShown, plainFields, type CredentialRow } from './credential-model'
import type { CredentialEdits } from './use-credential-edits'
import { withOverride } from './field-overrides'
import { FieldRow, TextRow } from './field-row'
import type { CredentialDetail } from './use-credentials'

export interface DetailsCardProps {
  readonly row: CredentialRow
  readonly detail: CredentialDetail
  readonly edits: CredentialEdits
  readonly readOnly: boolean
}

export function CredentialDetailsCard({ row, detail, edits, readOnly }: DetailsCardProps) {
  const { meta, data, setMeta, setData } = edits
  const fields = plainFields(detail.type.schema_definition).map((field) => withOverride(detail.type.name, field))
  return (
    <SettingsCard alwaysOpen title={DETAILS_TITLE} description={DETAILS_LINE} unsaved={edits.dirty} testId="credential-details">
      <TextRow label={NAME_LABEL} value={meta.name} onChange={(next) => setMeta('name', next)} readOnly={readOnly} testId="credential-name" />
      <TextRow label={DESCRIPTION_LABEL} value={meta.description} onChange={(next) => setMeta('description', next)} readOnly={readOnly} testId="credential-description" />
      <TextRow label={TAGS_LABEL} help={TAGS_HELP} value={meta.tags} onChange={(next) => setMeta('tags', next)} readOnly={readOnly} testId="credential-tags" />
      <SettingRow label={TYPE_LABEL} readOnly value={row.credential_type_display_name} />
      <SettingRow label={ENVIRONMENT_LABEL} help={ENVIRONMENT_HELP} readOnly value={row.environment} />
      {fields.filter((field) => isShown(field, data)).map((field) => (
        <FieldRow key={field.name} field={field} value={data[field.name]} readOnly={readOnly} onChange={(next) => setData(field.name, next)} />
      ))}
    </SettingsCard>
  )
}
