import type { TicketSaid } from '@/types/workflows'
import { sayTime } from './say'
import { Values } from './values'

/** The tickets that an approval waits for, as they were read last: whether each says yes, and what it is short of. */
export function Tickets({ tickets }: { tickets: TicketSaid[] }) {
  return (
    <>
      {tickets.map((ticket) => (
        <div key={ticket.says} className="space-y-1">
          <p className="break-words font-medium text-foreground">{ticket.says}: {ticket.short_of ? `no yes yet. ${ticket.short_of}` : 'it says yes'}</p>
          {ticket.at && <p className="break-words text-muted-foreground">Read {sayTime(ticket.at)}{ticket.set_by && `. Its status was set by ${ticket.set_by}`}</p>}
          <Values values={ticket.found} />
        </div>
      ))}
    </>
  )
}
