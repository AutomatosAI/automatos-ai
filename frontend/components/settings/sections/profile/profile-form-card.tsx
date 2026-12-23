'use client'

/**
 * PRD-293 US-403 (PRD-233 S6) — the local operator's profile card: the picture (or the initials) with the name and
 * the email, then display name, username and avatar URL, saved with the section's one Save, and the email as text
 * with the server's note on why it cannot be changed here. The card is one part of the section's draft: Save
 * sends only the fields that changed, a refused save keeps the edits and the bar says why, Discard puts the
 * profile back. Read-only, every field is drawn as text.
 */
import { useState } from 'react'

import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { Input } from '@/components/ui/input'
import type { ProfileResponse, ProfileUpdateRequest } from '@/lib/api-client'
import {
  AVATAR_HELP, AVATAR_LABEL, AVATAR_MAX_LENGTH, AVATAR_PLACEHOLDER, EMAIL_LABEL, NAME_HELP,
  NAME_LABEL, NAME_MAX_LENGTH, NAME_PLACEHOLDER, OPERATOR_FALLBACK, PROFILE_CARD_LINE, PROFILE_CARD_TITLE,
  PROFILE_PART_LABEL, USERNAME_LABEL, USERNAME_MAX_LENGTH, USERNAME_PLACEHOLDER,
} from './copy'
import { NO_EDITS, changedFields, shownFields, withEdit } from './profile-fields'
import type { ProfileField, ProfileFields } from './profile-fields'
import { ProfileIdentity } from './profile-identity'

/** The section's one area: this card. */
export const PROFILE_AREA = 'profile'
const PROFILE_PART_ID = 'profile'
const INPUT_CLASS = 'h-9 w-[260px] rounded-lg'

interface FieldRowProps {
  readonly field: ProfileField
  readonly label: string
  readonly help?: string
  readonly placeholder: string
  readonly maxLength: number
  readonly type?: 'text' | 'url'
  readonly shown: ProfileFields
  readonly readOnly: boolean
  readonly onEdit: (field: ProfileField, value: string) => void
}

function FieldRow({ field, label, help, placeholder, maxLength, type = 'text', shown, readOnly, onEdit }: FieldRowProps) {
  return (
    <SettingRow
      label={label} help={help} readOnly={readOnly} value={shown[field]} testId={`profile-${field}`}
      control={(ids) => (
        <Input id={ids.controlId} type={type} className={INPUT_CLASS} value={shown[field]} maxLength={maxLength}
          placeholder={placeholder} aria-describedby={ids.helpId}
          onChange={(event) => onEdit(field, event.target.value)} />
      )}
    />
  )
}

export interface ProfileFormCardProps {
  /** The profile as read. */
  readonly profile: ProfileResponse
  readonly readOnly: boolean
  /** Sends the changed fields; rejects when the server refused them. */
  readonly onSave: (changes: ProfileUpdateRequest) => Promise<void>
}

export function ProfileFormCard({ profile, readOnly, onSave }: ProfileFormCardProps) {
  const [edits, setEdits] = useState<Partial<ProfileFields>>(NO_EDITS)
  const changes = changedFields(profile, edits)
  const dirty = Object.keys(changes).length > 0
  useDraftPart({
    id: PROFILE_PART_ID,
    area: PROFILE_AREA,
    label: PROFILE_PART_LABEL,
    dirty,
    save: async () => {
      const sent = edits
      await onSave(changes)
      setEdits((now) => editsSinceSave(now, sent))
    },
    discard: () => setEdits(NO_EDITS),
  })
  const shown = shownFields(profile, edits)
  const edit = (field: ProfileField, value: string) => setEdits((previous) => withEdit(profile, previous, field, value))
  const rowProps = { shown, readOnly, onEdit: edit }
  return (
    <SettingsCard alwaysOpen title={PROFILE_CARD_TITLE} description={PROFILE_CARD_LINE} unsaved={dirty} testId="profile-card">
      <ProfileIdentity name={shown.name} email={profile.email} avatarUrl={shown.avatar_url} fallback={OPERATOR_FALLBACK} />
      <FieldRow field="name" label={NAME_LABEL} help={NAME_HELP} placeholder={NAME_PLACEHOLDER}
        maxLength={NAME_MAX_LENGTH} {...rowProps} />
      <FieldRow field="username" label={USERNAME_LABEL} placeholder={USERNAME_PLACEHOLDER}
        maxLength={USERNAME_MAX_LENGTH} {...rowProps} />
      <FieldRow field="avatar_url" label={AVATAR_LABEL} help={AVATAR_HELP} placeholder={AVATAR_PLACEHOLDER}
        maxLength={AVATAR_MAX_LENGTH} type="url" {...rowProps} />
      <SettingRow label={EMAIL_LABEL} readOnly value={profile.email ?? ''} lockedReason={profile.email_note}
        testId="profile-email" />
    </SettingsCard>
  )
}
