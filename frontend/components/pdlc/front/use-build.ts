'use client'

import { useState } from 'react'
import { useRouter } from 'next/navigation'

import { useCreateTask } from '@/hooks/use-board-tasks-api'
import { startTicketToMerge } from '@/lib/api/pdlc'
import { errorText, type ErrorText } from '@/lib/error-text'
import { pdlcChangeHref } from '@/lib/pdlc/old-links'
import { ticketNumber, type Numbered } from '@/lib/ticket-number'

const TITLE_MAX = 100

/** A ticket as the board's own API gives it. */
export interface OpenTicket extends Numbered {
  readonly id: number | string
  readonly title: string
}

/** The first line or sentence of what someone wrote, as the ticket's title. The whole text is its description. */
export function titleOf(text: string): string {
  const first = text.trim().split(/\n|(?<=[.!?])\s/, 1)[0].trim()
  if (first.length <= TITLE_MAX) return first
  const cut = first.slice(0, TITLE_MAX - 1)
  const word = cut.lastIndexOf(' ')
  return `${(word > TITLE_MAX / 2 ? cut.slice(0, word) : cut).trimEnd()}…`
}

/** The server looks a ticket up by its board number first, then by its row id: the number is never another's. */
function askedTicket(ticket: OpenTicket): number {
  return ticket.workspace_seq ?? Number(ticket.id)
}

export interface BuildState {
  readonly busy: boolean
  readonly error: ErrorText | null
  /** The ticket made from what was typed. It stays when starting fails, so a second try makes no second ticket. */
  readonly made: OpenTicket | null
  readonly fromText: (appId: string, text: string) => Promise<void>
  readonly fromTicket: (appId: string, ticket: OpenTicket) => Promise<void>
  /** Leaves the made ticket on the board and begins again. */
  readonly forget: () => void
}

/** Makes a ticket from what was typed, then has it built; or has a ticket that is there already built. */
export function useBuild(): BuildState {
  const router = useRouter()
  const createTask = useCreateTask()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorText | null>(null)
  const [made, setMade] = useState<OpenTicket | null>(null)

  const start = async (appId: string, ticket: OpenTicket, failed: string) => {
    try {
      const run = await startTicketToMerge({ app_id: appId, ticket_id: askedTicket(ticket) })
      router.push(pdlcChangeHref(run.run_id) as never)
    } catch (err) {
      setError(errorText(err, failed))
      setBusy(false)
    }
  }

  const ticketFor = async (text: string): Promise<OpenTicket | null> => {
    if (made) return made
    try {
      const ticket = (await createTask.mutateAsync({ title: titleOf(text), description: text.trim(), priority: 'medium' })) as OpenTicket
      setMade(ticket)
      return ticket
    } catch (err) {
      setError(errorText(err, 'What you wrote could not be saved as a ticket.'))
      setBusy(false)
      return null
    }
  }

  const begin = () => {
    setBusy(true)
    setError(null)
  }

  return {
    busy,
    error,
    made,
    fromText: async (appId, text) => {
      begin()
      const ticket = await ticketFor(text)
      if (ticket) await start(appId, ticket, `Ticket ${ticketNumber(ticket) ?? ''} is saved, but the work did not start.`.replace('  ', ' '))
    },
    fromTicket: async (appId, ticket) => {
      begin()
      await start(appId, ticket, 'The work did not start.')
    },
    forget: () => {
      setMade(null)
      setError(null)
    },
  }
}
