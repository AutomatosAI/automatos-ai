/**
 * PRD-315 7.3: a command a running session holds is answered with the server's own words, `allow` or `deny`
 * (services/cli_host_service.py SESSION_HOLD_OPTIONS), and its card drew them as the buttons. The buttons say Approve
 * and Reject, as every other decision does; what is sent does not change. Any other question keeps its own options.
 */
import type { ApprovalGrant } from '@/lib/api-client'
import { APPROVE, REJECT } from '@/lib/governance/approval-words'

type Asked = Pick<ApprovalGrant, 'options' | 'question_md'>

const ALLOW = 'allow'
const HOLD_WORDS: ReadonlyMap<string, string> = new Map([[ALLOW, APPROVE], ['deny', REJECT]])
/** The question's last line, written for a reply with no buttons (Telegram). */
const HOW_TO_REPLY = /\s*Answer `allow` or `deny`\.\s*$/

/** Whether the question is a held command: its options are exactly the server's two words. */
function isHold({ options }: Asked): boolean {
  return Array.isArray(options) && options.length === HOLD_WORDS.size
    && options.every((option) => HOLD_WORDS.has(option.toLowerCase()))
}

/** An option as its button says it. */
export function optionWord(asked: Asked, option: string): string {
  return (isHold(asked) && HOLD_WORDS.get(option.toLowerCase())) || option
}

/** The word on the button as a whole reply, and nothing with it. */
const JUST_APPROVE = new RegExp(`^${APPROVE}[.!]?$`, 'i')

/**
 * What a typed answer sends. On a held command the server reads anything that does not start with `allow` as a no, so
 * the button's own word, "Approve", is sent as `allow`. Only the word by itself: a reply that says more ("approve only
 * the first one") is not a yes to the whole command, so it goes as typed.
 */
export function typedAnswer(asked: Asked, typed: string): string {
  return isHold(asked) && JUST_APPROVE.test(typed.trim()) ? ALLOW : typed
}

/** The question as its card shows it: a held command's, without the line about replying in text. */
export function askedText(asked: Asked): string {
  const text = asked.question_md ?? ''
  return isHold(asked) ? text.replace(HOW_TO_REPLY, '') : text
}
