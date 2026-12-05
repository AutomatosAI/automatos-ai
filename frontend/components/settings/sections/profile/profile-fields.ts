/**
 * PRD-293 US-403 (PRD-233 S6) — the local operator's profile as a form: the three fields `PUT /api/profile`
 * accepts (display name, username, avatar URL), what changed against the profile as read, and the server's
 * refusal in words. Email is never sent: it is the key the local session finds the operator's row by.
 */
import { DraftRefusal, refusalOf } from '@/components/shared/page/draft/draft-model'
import type { ProfileResponse, ProfileUpdateRequest } from '@/lib/api-client'

export interface ProfileFields {
  readonly name: string
  readonly username: string
  readonly avatar_url: string
}

export type ProfileField = keyof ProfileFields

export const PROFILE_FIELDS: readonly ProfileField[] = ['name', 'username', 'avatar_url']

export const NO_EDITS: Partial<ProfileFields> = {}

export function fieldsOf(profile: ProfileResponse): ProfileFields {
  return {
    name: profile.name ?? '',
    username: profile.username ?? '',
    avatar_url: profile.avatar_url ?? '',
  }
}

/** The form as shown: the profile as read, with the edits over it. */
export function shownFields(profile: ProfileResponse, edits: Partial<ProfileFields>): ProfileFields {
  return { ...fieldsOf(profile), ...edits }
}

/** The edits after typing `value` into `field`: a value that puts the read one back is no edit. */
export function withEdit(
  profile: ProfileResponse, edits: Partial<ProfileFields>, field: ProfileField, value: string,
): Partial<ProfileFields> {
  const others = Object.fromEntries(Object.entries(edits).filter(([key]) => key !== field)) as Partial<ProfileFields>
  return value === fieldsOf(profile)[field] ? others : { ...others, [field]: value }
}

/** Only the fields that differ from the profile as read: `PUT /api/profile` is partial. */
export function changedFields(profile: ProfileResponse, edits: Partial<ProfileFields>): ProfileUpdateRequest {
  const read = fieldsOf(profile)
  return PROFILE_FIELDS.reduce<ProfileUpdateRequest>((changed, field) => {
    const value = edits[field]
    return value === undefined || value === read[field] ? changed : { ...changed, [field]: value }
  }, {})
}

/** apiClient throws the route's `detail`; a FastAPI 422 detail arrives as the JSON of a list. */
export function readableError(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error)
  if (!message.startsWith('[')) return message
  try {
    const items = JSON.parse(message) as Array<{ loc?: unknown[]; msg?: string }>
    return items
      .map((item) => {
        const field = item.loc && item.loc.length > 0 ? String(item.loc[item.loc.length - 1]) : 'field'
        return `${field}: ${item.msg ?? 'invalid'}`
      })
      .join('; ')
  } catch {
    return message
  }
}

/**
 * A refused save as the Save bar shows it: the server's sentence, made readable, for a refusal (4xx); any other
 * failure is passed on as it is, so the bar says only that it was not saved and leaks nothing.
 */
export function refusalToShow(error: unknown): unknown {
  return refusalOf(error) === null ? error : new DraftRefusal(readableError(error))
}
