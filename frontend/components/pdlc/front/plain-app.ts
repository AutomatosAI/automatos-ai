import type { PdlcApprovalPolicy } from '@/lib/api/pdlc'
import type { PdlcAppWords, PdlcFinishedWords } from '@/lib/api/pdlc-words'
import { dayWords } from '@/lib/pdlc/day-words'

/** "Working. Its tests passed the last time we checked. Last released on 19 December." */
export function appSentence(app: PdlcAppWords): string {
  const day = dayWords(app.at)
  return app.at_text && day ? `${app.text} ${app.at_text} ${day}.` : app.text
}

/** The end of such a sentence: who approved it, if it says so, and the full stop. The day belongs before that. */
const FINISHED_END = /(?:, approved by [^”]*)?\.?$/

/** "“Faster search” was released in Customer Portal on Tuesday, approved by Priya." */
export function finishedSentence(item: PdlcFinishedWords): string {
  const day = dayWords(item.at)
  return day ? item.text.replace(FINISHED_END, (end) => ` ${day}${end || '.'}`) : item.text
}

/** "northwind/customer-portal" read as a name: "Customer Portal". A name someone wrote with capitals is left alone. */
export function readableAppName(name: string): string {
  const last = name.split('/').pop() || name
  if (/[A-Z\s]/.test(last)) return last
  return last.split(/[-_.]+/).filter(Boolean).map((word) => word[0].toUpperCase() + word.slice(1)).join(' ') || last
}

/** "One more is needed.": how many people still have to approve. */
export function moreNeeded(count: number): string {
  return `${COUNT_WORDS[count] ?? String(count)} more ${count === 1 ? 'is' : 'are'} needed.`
}

const COUNT_WORDS = ['No', 'One', 'Two', 'Three', 'Four', 'Five'] as const

function people(count: number, other: boolean): string {
  const word = COUNT_WORDS[count] ?? String(count)
  return `${word}${other ? ' other' : ''} ${count === 1 ? 'person' : 'people'}`
}

/** Who has to approve a change, from the workspace's own rule. */
export function approvalWords(policy: PdlcApprovalPolicy): string {
  const sensitive = policy.sensitive_approvals_needed
  if (policy.policy === 'flexible') return 'One person, who may be the one who made the change.'
  if (policy.policy === 'separate_when_sensitive') {
    return `One person, who may be the one who made the change. ${people(sensitive, true)} when the change is sensitive.`
  }
  return `Someone other than the person who made the change. ${people(sensitive, false)} when the change is sensitive.`
}
