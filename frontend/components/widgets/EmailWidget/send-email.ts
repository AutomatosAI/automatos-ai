/** Sending what someone wrote in the email widget, through the API's own send and reply routes. */

import { apiClient } from '@/lib/api-client'
import type { EmailDraft, EmailFull } from '../types'

/** Both routes answer 200 with `success: false` when the mail provider refuses. */
interface SendAnswer {
  success: boolean
  error?: string | null
}

export type SendOutcome = { sent: true } | { sent: false; title: string; reason?: string }

export const NOT_SENT = "The email wasn't sent"
export const SEND_UNCONFIRMED = "Couldn't confirm the email was sent"
const KEPT = 'Your draft is still here.'

/** The subject without any "Re:" before it, however many and in whatever case mail programs put there. */
const bareSubject = (subject: string) => subject.replace(/^(\s*re:)+/i, '').trim()

/**
 * Whether the draft is still a reply to `original`. The reply route answers the sender under the
 * thread's own subject and takes neither from the draft, so a draft sent to someone else or under
 * another subject goes out as a new email: it reaches exactly who the form says.
 */
function isPlainReply(draft: EmailDraft, original: EmailFull): boolean {
  return (
    draft.to.length === 1 &&
    draft.to[0].toLowerCase() === original.from.email.toLowerCase() &&
    bareSubject(draft.subject) === bareSubject(original.subject)
  )
}

function post(draft: EmailDraft, replyTo: EmailFull | undefined): Promise<SendAnswer | null> {
  const { to, cc, bcc, subject, body } = draft
  if (!replyTo || !isPlainReply(draft, replyTo)) {
    return apiClient.post<SendAnswer>('/api/emails', { to, cc, bcc, subject, body })
  }
  // The API reads from the email whichever of these two is missing.
  const answers = { thread_id: replyTo.threadId, recipient_email: to[0] }
  return apiClient.post<SendAnswer>(`/api/emails/${encodeURIComponent(replyTo.id)}/reply`, { body, cc, bcc, ...answers })
}

/** Send the draft once. Never throws: a failure comes back with the words to show. */
export async function sendEmail(draft: EmailDraft, replyTo?: EmailFull): Promise<SendOutcome> {
  if (!draft.body.trim()) return { sent: false, title: NOT_SENT, reason: 'Write a message first.' }
  try {
    const answer = await post(draft, replyTo)
    if (answer?.success) return { sent: true }
    return { sent: false, title: NOT_SENT, reason: answer?.error || KEPT }
  } catch (error) {
    // fetch throws a TypeError when the connection drops, which can be after the email left.
    if (error instanceof TypeError) {
      return { sent: false, title: SEND_UNCONFIRMED, reason: `Look in your Sent folder before you try again. ${KEPT}` }
    }
    return { sent: false, title: NOT_SENT, reason: error instanceof Error && error.message ? error.message : KEPT }
  }
}
