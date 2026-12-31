/**
 * What to tell someone when a call failed. The server's own words are shown when they are a sentence a person can
 * act on; anything else (a status text, a code, JSON, a stack trace) goes under "Details", behind what failed and
 * what to do next. `ErrorNote` (components/shared/error-note.tsx) draws it.
 */
export interface ErrorText {
  readonly message: string
  /** The words as they were sent, when `message` does not already say them. */
  readonly details?: string
}

const MAX_READABLE = 300
const MAX_DETAILS = 4000
/** What browsers say when no answer came at all. */
const UNREACHABLE_RE = /^(?:typeerror: )?(?:failed to fetch|load failed|network request failed|networkerror\b.*)\.?$/i
const STATUS_TEXT_RE = /^(?:HTTP \d{3}|bad request|unauthorized|forbidden|not found|conflict|unprocessable (?:entity|content)|too many requests|internal server error|bad gateway|service unavailable|gateway time-?out)\.?$/i
/** JSON, tracebacks, exception names, permission names, module paths and addresses. */
const TECHNICAL_RE = /[{}[\]]|\b[a-z_]+:[a-z_]+\b|traceback|exception|\b\w*Error:|::|\bat \S+:\d+|0x[0-9a-f]{6,}|\berrno\b/i
const SQL_RE = /\b(?:SELECT|INSERT|UPDATE|DELETE)\b.*\b(?:FROM|INTO|SET)\b/

/** Names from the code. A refusal (4xx) was worded for the person refused, so there they are let through. */
const CODE_NAME_RE = /[<>]|\b[a-z0-9]+_[a-z0-9_]+\b/i

const SENTENCE_RE = /^[A-Z"'“‘]\S*\s/
/** A refusal may start with a thing's own name ("order_id has to be a number"). Two or three words are a code's. */
const REFUSAL_RE = /^(?:[A-Z"'“‘]\S*\s|(?:\S+\s+){3}\S)/

const NEXT_STEP: Readonly<Record<number, string>> = {
  400: 'Check what you entered, then try again.',
  401: 'Sign in again, then try again.',
  403: 'You may not have permission. Ask a workspace admin.',
  404: 'It may have been removed. Refresh the page.',
  409: 'Something changed since this page loaded. Refresh the page, then try again.',
  422: 'Check what you entered, then try again.',
  429: 'There were too many tries. Wait a minute, then try again.',
}
const NEXT_STEP_OTHERWISE = 'Try again. If it keeps happening, send the details to your admin.'
const NEXT_STEP_WITHOUT_DETAILS = 'Try again.'
const NEXT_STEP_UNREACHABLE = "Automatos can't be reached. Check your connection, then try again."

function textOf(value: unknown): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value.trim() : null
}

/** What was sent: the body's `detail` (or its `message`), else the error's own message. */
function sentText(err: unknown): string | null {
  if (typeof err === 'string') return textOf(err)
  if (!err || typeof err !== 'object') return null
  const { body, detail: own, message, status } = err as { body?: unknown; detail?: unknown; message?: unknown; status?: unknown }
  if (status === 401 && textOf(message)) return textOf(message) // the api client words an ended session itself
  const detail = body && typeof body === 'object' && 'detail' in body ? (body as { detail: unknown }).detail : own
  const structured = detail && typeof detail === 'object' ? (detail as { message?: unknown }).message : detail
  return textOf(structured) ?? textOf(message)
}

/** True for the browser's own errors about code ("Cannot read properties of undefined"): no one wrote those for a reader. */
function isCodeFault(err: unknown): boolean {
  return err instanceof TypeError || err instanceof ReferenceError || err instanceof SyntaxError || err instanceof RangeError
}

const isRefusal = (status: unknown): boolean => typeof status === 'number' && status >= 400 && status < 500

/** True for a sentence written for a person: several words, with nothing technical in them. */
export function isReadable(text: string, refused = false): boolean {
  return (
    text.length <= MAX_READABLE &&
    (refused ? REFUSAL_RE : SENTENCE_RE).test(text) &&
    !STATUS_TEXT_RE.test(text) &&
    !TECHNICAL_RE.test(text) &&
    !SQL_RE.test(text) &&
    (refused || !CODE_NAME_RE.test(text))
  )
}

/** `failed` says what did not work, as a sentence: "Could not load the environments." */
export function errorText(err: unknown, failed: string): ErrorText {
  const sent = sentText(err)
  const status = (err as { status?: unknown } | null | undefined)?.status
  if (sent && typeof status !== 'number' && UNREACHABLE_RE.test(sent)) return { message: `${failed} ${NEXT_STEP_UNREACHABLE}` }
  if (sent && !isCodeFault(err) && isReadable(sent, isRefusal(status))) return { message: sent }
  const known = typeof status === 'number' ? NEXT_STEP[status] : undefined
  if (!sent) return { message: `${failed} ${known ?? NEXT_STEP_WITHOUT_DETAILS}` }
  return { message: `${failed} ${known ?? NEXT_STEP_OTHERWISE}`, details: sent.slice(0, MAX_DETAILS) }
}

const COULD_NOT_RELOAD = 'Could not reload.'

/** For a page that still shows what it had: it always says first that this is not the newest. */
export function reloadErrorText(err: unknown): ErrorText {
  const told = errorText(err, COULD_NOT_RELOAD)
  return told.message.startsWith(COULD_NOT_RELOAD) ? told : { ...told, message: `${COULD_NOT_RELOAD} ${told.message}` }
}
