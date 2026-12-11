'use client'

/**
 * PRD-288 §11.4 (D38) and PRD-300 §5.2 (US-221): `Button`. It raises its A2UI action, one of four events, and the
 * page's host acts on it (./page-actions.tsx): it opens a page of the module (keeping the record the address names),
 * opens the room or the board ticket a field of that record holds, or asks and then runs a declared action on that
 * record. The button itself only draws what may be pressed:
 *
 * - A page's button is a link to the page, so it can still be opened in a new tab; a plain click raises the event.
 * - A room's or a ticket's button (PRD-290 §5.6, US-203) is drawn only when the server says this viewer may open what
 *   the record's field names (`useModulePageOpens`), so a person who is not a member of the room never sees it.
 * - An action's button is enabled only when the caller may run it, records may be written and the address names a
 *   record; it is hidden once the record already holds what the action sets.
 */
import Link from 'next/link'
import type { MouseEvent } from 'react'

import { Button } from '@/components/ui/button'
import { useModulePageOpens } from '@/hooks/use-module-page-opens'
import { useModuleRecord } from '@/hooks/use-module-records'
import { pageHref } from '@/lib/described-pages/address'
import { ACTION_NEEDS_RECORD, UNREADABLE_RECORDS, unknownActionSentence } from '@/lib/described-pages/labels'
import { openHref } from '@/lib/described-pages/opens'
import type { ComponentOf, RecordActionView } from '@/lib/described-pages/types'
import { actionOf, isActionAlreadyApplied, typeOf } from '@/lib/described-pages/values'

import { PartNote, useDescribedPage } from './scope'

type ButtonComponent = ComponentOf<'Button'>
type Raise = () => void

const MAIN_BUTTON = 0

/** A plain left click raises the event; a click that opens a new tab or window is left to the browser. */
function raisedBy(raise: Raise) {
  return (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.button !== MAIN_BUTTON || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    raise()
  }
}

function OpenButton({ label, page, raise }: { label: string; page: string; raise: Raise }) {
  const { pages, recordId } = useDescribedPage()
  const href = pageHref(pages, page, recordId)
  if (href === null) return <Button variant="outline" disabled>{label}</Button>
  return (
    <Button asChild variant="outline">
      <Link href={href} onClick={raisedBy(raise)}>{label}</Link>
    </Button>
  )
}

/** A room or ticket button: drawn only when the server says this viewer may open what the record's field names. */
function TargetButton({ id, label, raise }: { id: string; label: string; raise: Raise }) {
  const { moduleId, pageId, recordId } = useDescribedPage()
  const opens = useModulePageOpens(moduleId, pageId, recordId)
  const opened = opens.data?.[id]
  if (opened === undefined) return null
  return (
    <Button asChild variant="outline">
      <Link href={openHref(opened)} onClick={raisedBy(raise)}>{label}</Link>
    </Button>
  )
}

interface ActionButtonProps {
  readonly label: string
  readonly action: RecordActionView
  readonly writable: boolean
  readonly raise: Raise
}

function ActionButton({ label, action, writable, raise }: ActionButtonProps) {
  const { moduleId, records, recordId } = useDescribedPage()
  const hasSet = action.set !== undefined && Object.keys(action.set).length > 0
  const canReadTarget = records !== null && typeOf(records, action.type)?.can_read === true
  const currentRecord = useModuleRecord(moduleId, action.type, hasSet && canReadTarget ? recordId : null)
  const alreadyApplied = isActionAlreadyApplied(action, currentRecord.data)
  const enabled = action.can_run && writable && recordId !== null && !alreadyApplied
  if (alreadyApplied) return null
  return (
    <div className="space-y-1">
      <Button type="button" disabled={!enabled} onClick={raise}>
        {label}
      </Button>
      {recordId === null && <PartNote>{ACTION_NEEDS_RECORD}</PartNote>}
    </div>
  )
}

function RecordActionButton({ label, name, raise }: { label: string; name: string; raise: Raise }) {
  const { records } = useDescribedPage()
  if (records === null) return <PartNote>{UNREADABLE_RECORDS}</PartNote>
  const action = actionOf(records, name)
  if (action === undefined) return <PartNote>{unknownActionSentence(name)}</PartNote>
  return <ActionButton label={label} action={action} writable={records.writable} raise={raise} />
}

export function PageButton({ component, raise }: { component: ButtonComponent; raise: Raise }) {
  const { label, action } = component
  switch (action.event.name) {
    case 'open_page':
      return <OpenButton label={label} page={action.event.context.page} raise={raise} />
    case 'open_room':
    case 'open_ticket':
      return <TargetButton id={component.id} label={label} raise={raise} />
    case 'record_action':
      return <RecordActionButton label={label} name={action.event.context.action} raise={raise} />
  }
}
