const CONTROL_CHARS = /[\u0000-\u001f\u007f]/
const DUMMY_ORIGIN = 'https://automatos.local'

/**
 * Validates that a redirect target is a safe relative internal path (e.g. `/marketplace?tab=agents`).
 * Rejects protocol-relative URLs (`//...`), absolute external URLs, backslashes, and control chars.
 */
export function getSafeRedirectUrl(raw: string | null | undefined, fallback = '/'): string {
  if (typeof raw !== 'string' || raw.length === 0) return fallback
  if (!raw.startsWith('/') || raw.startsWith('//')) return fallback
  if (raw.includes('\\') || CONTROL_CHARS.test(raw)) return fallback

  try {
    const parsed = new URL(raw, DUMMY_ORIGIN)
    if (parsed.origin !== DUMMY_ORIGIN || !parsed.pathname.startsWith('/')) {
      return fallback
    }
    return `${parsed.pathname}${parsed.search}${parsed.hash}`
  } catch {
    return fallback
  }
}
