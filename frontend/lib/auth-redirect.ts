/**
 * Helpers for validating internal auth redirect targets and reading Clerk error messages.
 *
 * Used by `/sign-up` and `/sso-callback` so `redirect_url` parameters (for example from
 * Marketplace or invitation links) survive OAuth and email verification without opening
 * an open-redirect vulnerability.
 */

const DEFAULT_REDIRECT = '/'
const CONTROL_CHARS = /[\x00-\x1f\x7f]/
const DUMMY_ORIGIN = 'http://localhost'

/**
 * Return `raw` when it is a safe relative internal path (starting with a single `/`),
 * or `'/'` for empty, protocol-relative (`//evil.example`), external, or malformed values.
 */
export function sanitizeRedirectUrl(raw: string | null | undefined): string {
  if (typeof raw !== 'string') return DEFAULT_REDIRECT
  const trimmed = raw.trim()
  if (
    !trimmed ||
    !trimmed.startsWith('/') ||
    trimmed.startsWith('//') ||
    trimmed.includes('\\') ||
    CONTROL_CHARS.test(trimmed)
  ) {
    return DEFAULT_REDIRECT
  }

  try {
    const parsed = new URL(trimmed, DUMMY_ORIGIN)
    if (parsed.origin !== DUMMY_ORIGIN) return DEFAULT_REDIRECT
    return `${parsed.pathname}${parsed.search}${parsed.hash}`
  } catch {
    return DEFAULT_REDIRECT
  }
}

/** Build the `/sso-callback` URL carrying a sanitized `redirect_url` when not `'/'`. */
export function buildSsoCallbackUrl(redirectTarget: string): string {
  const safeTarget = sanitizeRedirectUrl(redirectTarget)
  if (safeTarget === DEFAULT_REDIRECT) return '/sso-callback'
  return `/sso-callback?${new URLSearchParams({ redirect_url: safeTarget }).toString()}`
}

interface ClerkErrorItem {
  code?: string
  message?: string
  longMessage?: string
}

interface ClerkErrorLike {
  errors?: ClerkErrorItem[]
}

/** Extract the first Clerk error code, or `''` if unavailable. */
export function extractClerkErrorCode(err: unknown): string {
  const first = (err as ClerkErrorLike | null | undefined)?.errors?.[0]
  return typeof first?.code === 'string' ? first.code : ''
}

/** Extract the first user-facing Clerk error message, or `''` if unavailable. */
export function extractClerkErrorMessage(err: unknown): string {
  const first = (err as ClerkErrorLike | null | undefined)?.errors?.[0]
  if (typeof first?.longMessage === 'string' && first.longMessage) return first.longMessage
  if (typeof first?.message === 'string' && first.message) return first.message
  return ''
}
