/**
 * PRD-316 §4.3 — a browser moves the digits and marks around letters that are written right to left. This keeps every
 * character of a file, a value or a query where it is. It lives here because the build reads class names from
 * `components/`, and not from `lib/`: a name only `lib/` holds has no style.
 */
export const AS_WRITTEN = '[direction:ltr] [unicode-bidi:bidi-override]'
