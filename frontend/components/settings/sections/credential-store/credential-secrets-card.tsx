'use client'

/**
 * PRD-293 US-407, §4.7, D32 — the Secrets card of an opened credential: one `SecretField` for each secret field of
 * its type, drawn as Set or Not set, never with its value. Each is saved on its own with its own button, takes no
 * part in the section's Save, and an empty value is never sent.
 */
import { SecretField } from '@/components/settings/parts/secret-field'
import { SettingsCard } from '@/components/settings/parts/settings-card'

import { NO_SECRETS, SECRETS_LINE, SECRETS_TITLE } from './copy'
import { bridgeNoteOf, saveSecret, type BridgeNote } from './credential-commands'
import { secretFields, type CredentialRow } from './credential-model'
import { useCredentialRequests } from '@/components/shared/credentials/use-credential-requests'
import { withOverride } from './field-overrides'
import { useRefreshCredentials, type CredentialDetail } from './use-credentials'

export interface SecretsCardProps {
  readonly row: CredentialRow
  readonly detail: CredentialDetail
  readonly readOnly: boolean
  readonly onNote: (note: BridgeNote | null) => void
}

export function CredentialSecretsCard({ row, detail, readOnly, onNote }: SecretsCardProps) {
  const refresh = useRefreshCredentials()
  const { update } = useCredentialRequests()
  const fields = secretFields(detail.type.schema_definition).map((field) => withOverride(detail.type.name, field))
  const save = (name: string) => async (value: string) => {
    const answer = await saveSecret(update, row.id, name, value)
    onNote(bridgeNoteOf(answer))
    await refresh()
  }
  return (
    <SettingsCard alwaysOpen title={SECRETS_TITLE} description={SECRETS_LINE} testId="credential-secrets">
      {fields.length === 0 && <p className="m-0 py-4 text-[13px] text-muted-foreground">{NO_SECRETS}</p>}
      {fields.map((field) => (
        <SecretField
          key={field.name} label={field.displayName} help={field.description} readOnly={readOnly}
          isSet={detail.secretsSet.includes(field.name)} onSave={save(field.name)} testId={`credential-secret-${field.name}`}
        />
      ))}
    </SettingsCard>
  )
}
