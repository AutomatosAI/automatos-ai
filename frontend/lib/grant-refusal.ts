/**
 * Who may read the approval grants, as the server decided it (PRD-266 D16, US-006b; PRD-292).
 *
 * The approvals (every kind but a question) are read, granted and denied by owners, admins and
 * editors (the backend's `require_workspace_answerer`). An agent's question is read by every
 * workspace role and answered by owners, admins, editors and members (PRD-292, owner's decision of
 * 4 Dec 2026: questions are read by every workspace role and answered by members too; approvals
 * unchanged); a viewer reads it only. A refused read is a 403. The Questions tab and the Governance
 * approvals inbox never work that out themselves: they read the status the api client carries on
 * its error, say the refusal plainly in their own line, and keep their own load-error line for any
 * other failure.
 */

const FORBIDDEN_STATUS = 403

/** The line a refused (403) read of the approvals shows (the server's `ANSWERER_ONLY`). */
export const APPROVALS_REFUSAL_LINE = 'Only owners, admins and editors can approve or reject approvals.'

/** The line a refused (403) read of the questions shows (the server's `QUESTION_READER_ONLY`). */
export const QUESTIONS_REFUSAL_LINE = 'Only people in this workspace can read its questions.'

/** `refusal` for a 403, else the surface's own `loadError`. */
export function grantsLoadErrorLine(error: unknown, loadError: string, refusal: string): string {
  const status = (error as { status?: unknown } | null)?.status
  return status === FORBIDDEN_STATUS ? refusal : loadError
}
