/**
 * PRD-293 US-410, US-203, D12 — the words of Settings → Logging and its two rows: the log level, which an
 * operator changes and which applies within about a minute, and the log format, which only the environment sets.
 */

export const LOGGING_CATEGORY = 'system_logging'
export const LEVEL_KEY = 'log_level'
export const FORMAT_KEY = 'log_format'

export const LOG_LEVELS = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'] as const
const LOG_FORMAT_LABELS: Readonly<Record<string, string>> = { text: 'Text', json: 'JSON' }
export const DEFAULT_LOG_FORMAT = 'text'

export const LOGGING_CARD_TITLE = 'Logging'
export const LOGGING_CARD_LINE = 'How much the server writes to its log, and how each line is written.'
export const LOGGING_PART_LABEL = 'Logging'

export const LEVEL_LABEL = 'Log level'
export const LEVEL_HELP = 'The least serious message the server writes to its log.'
export const LEVEL_APPLIES = 'A change applies within about a minute, in every API process. No restart is needed.'
export const LEVEL_PLACEHOLDER = 'Select log level'

export const FORMAT_LABEL = 'Log format'
export const FORMAT_HELP = 'How each log line is written: as text, or as one JSON record per line.'
export const FORMAT_REASON = 'Set by the environment (LOG_FORMAT) when each process starts. It is not changed here.'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'The log keeps its level and format.'

export function formatLabel(format: string): string {
  return LOG_FORMAT_LABELS[format] ?? format
}
