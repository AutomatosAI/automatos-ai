import type { PdlcApprovalPolicy } from '@/lib/api/pdlc'

/** "northwind/customer-portal" read as a name: "Customer Portal". A name someone wrote with capitals is left alone. */
export function readableAppName(name: string): string {
  const last = name.split('/').pop() || name
  if (/[A-Z\s]/.test(last)) return last
  return last.split(/[-_.]+/).filter(Boolean).map((word) => word[0].toUpperCase() + word.slice(1)).join(' ') || last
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
