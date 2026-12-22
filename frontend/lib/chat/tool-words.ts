/**
 * PRD-315 5.7 — a tool call in plain words: "Searching your documents", "Created a ticket", "Could not read a file".
 * One place for every line that names a tool to a person; the words themselves are in ./tool-phrases.ts. A tool nobody
 * wrote words for reads as its name's own verb and thing ("Updated the social plan"), so a raw name with underscores
 * never reaches the page. The tool's own name stays behind the line's arrow (components/chatbot/activity-trail.tsx).
 */
import type { ToolCall } from '@/types'
import {
  APP_NAMES, CHECKED_ENDINGS, IRREGULAR_VERBS, PHRASES, PLAIN_VERBS, PLAIN_WORDS, SOURCE_WORDS, VERBS, WRAPPERS,
  type Phrase,
} from './tool-phrases'

type Form = 'base' | 'running' | 'done' | 'failed'
type NamedCall = Pick<ToolCall, 'toolName' | 'input'>
type CallInState = NamedCall & Pick<ToolCall, 'state' | 'waiting' | 'skipped'>

/** Prefixes a tool's name carries for the platform or its protocol, not for a person. */
const PREFIXES = /^(mcp__|platform_)/
/** The fields a wrapper's input names the real action in, most exact first. */
const ACTION_FIELDS = ['action', 'tool_slug', 'action_name', 'app'] as const
const COMPOSIO = 'composio_execute'
/** A connected app's action is an all-capitals slug: GMAIL_SEND_EMAIL. */
const APP_SLUG = /^[A-Z][A-Z0-9]*(_[A-Z0-9]+)+$/
/** Words that already say which one, or join on, so no "the" goes before them. */
const NO_ARTICLE: ReadonlySet<string> = new Set([
  'a', 'all', 'an', 'as', 'by', 'for', 'from', 'in', 'my', 'of', 'on', 'the', 'to', 'with', 'your',
])
const SILENT_E = /e$/
const CONSONANT_Y = /[^aeiou]y$/

/** "searchKnowledge", "search-knowledge" and "SEARCH_KNOWLEDGE" as search_knowledge. */
function snake(name: string): string {
  return name
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .replace(/[^A-Za-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .toLowerCase()
}

/** `key`'s own entry in a table, or undefined: a tool may be called anything, "constructor" included. */
function entry<T>(table: Readonly<Record<string, T>>, key: string): T | undefined {
  return Object.prototype.hasOwnProperty.call(table, key) ? table[key] : undefined
}

const wordsOf = (name: string): string[] => snake(name).split('_').filter(Boolean)
const plain = (words: readonly string[]): string => words.map((word) => entry(PLAIN_WORDS, word) ?? word).join(' ')
const capital = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1)
const verbFor = (word: string): string | undefined => entry(PLAIN_VERBS, word) ?? (VERBS.has(word) ? word : undefined)

/** A verb and its thing read out of the words of a name nobody wrote a phrase for. */
function readPhrase(words: readonly string[]): Phrase {
  const [first = '', ...rest] = words
  const verb = verbFor(first)
  if (verb) {
    const article = rest.length > 0 && !NO_ARTICLE.has(rest[0]) ? 'the ' : ''
    return [verb, `${article}${plain(rest)}`]
  }
  if (CHECKED_ENDINGS.has(words[words.length - 1] ?? '')) return ['check', `the ${plain(words)}`]
  return ['use', words.length > 0 ? plain(words) : 'a tool']
}

interface Said {
  readonly phrase: Phrase
  /** The connected app that did it, said first: "Gmail: sent the email". */
  readonly app?: string
}

/** The words of an app's name at the start of its action's: two when they are one app's (ONE_DRIVE), else one. */
function appLength(words: readonly string[]): number {
  return entry(APP_NAMES, words.slice(0, 2).join('')) ? 2 : 1
}

/** A connected app's action: the app, then what it did. An app alone, or an action that starts with no verb, was used. */
function readAppAction(slug: string): Said {
  const words = wordsOf(slug)
  const length = appLength(words)
  const app = entry(APP_NAMES, words.slice(0, length).join('')) ?? capital(words[0] ?? '')
  const action = words.slice(length)
  if (action.length === 0) return { phrase: ['use', app] }
  if (!verbFor(action[0])) return { phrase: ['use', `${app}: ${plain(action)}`] }
  return { app, phrase: readPhrase(action) }
}

/** The action a wrapper carries in its input ("platform_execute" with `action`), or null for a plain tool. */
function wrappedAction({ toolName, input }: NamedCall): string | null {
  if (!entry(WRAPPERS, toolName) || input === null || typeof input !== 'object') return null
  const fields = input as Readonly<Record<string, unknown>>
  const named = ACTION_FIELDS.map((field) => fields[field]).find((value) => typeof value === 'string' && value.trim())
  return typeof named === 'string' ? named.trim() : null
}

function phraseOf(call: NamedCall): Said {
  const action = wrappedAction(call)
  const wrapper = entry(WRAPPERS, call.toolName)
  if (wrapper && action === null) return { phrase: wrapper }
  const name = action ?? call.toolName
  if (APP_SLUG.test(name) || (action !== null && call.toolName === COMPOSIO)) return readAppAction(name)
  const key = snake(name.replace(PREFIXES, ''))
  return { phrase: entry(PHRASES, key) ?? readPhrase(wordsOf(key)) }
}

/** [while it runs, once done] of a verb's first word, by the spelling rules or the irregular list. */
function forms(verb: string): readonly [string, string] {
  const irregular = entry(IRREGULAR_VERBS, verb)
  if (irregular) return irregular
  if (SILENT_E.test(verb)) return [`${verb.slice(0, -1)}ing`, `${verb}d`]
  if (CONSONANT_Y.test(verb)) return [`${verb}ing`, `${verb.slice(0, -1)}ied`]
  return [`${verb}ing`, `${verb}ed`]
}

/** The verb as the call's state says it; of "look up", only "look" changes. */
function conjugated(verb: string, form: Form): string {
  if (form === 'base') return verb
  if (form === 'failed') return `could not ${verb}`
  const [first, ...rest] = verb.split(' ')
  return [forms(first)[form === 'running' ? 0 : 1], ...rest].join(' ')
}

/** An ask waiting for the owner, and a call that never ran, have not done the thing: they say what it is. */
function formOf({ state, waiting, skipped }: CallInState): Form {
  if (waiting) return 'base'
  if (state === 'running') return 'running'
  if (state === 'error') return 'failed'
  return skipped ? 'base' : 'done'
}

/** What a tool call does, did, or could not do, in words. */
export function toolWords(call: CallInState): string {
  const { phrase: [verb, thing], app } = phraseOf(call)
  const line = `${conjugated(verb, formOf(call))} ${thing}`.trim()
  return app ? `${app}: ${line}` : capital(line)
}

/** The tool's own name, for the detail behind the arrow: the action when the tool only carries one. */
export function toolOwnName(call: NamedCall): string {
  return wrappedAction(call) ?? call.toolName
}

/** The small label under a reply: plain words for the sources old replies were saved with, any other as written. */
export function sourceWords(source: string): string {
  return entry(SOURCE_WORDS, source.toLowerCase()) ?? source
}
