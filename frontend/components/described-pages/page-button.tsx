'use client'

/**
 * PRD-288 §11.4 (D38) — `Button`: opens a page of the module (keeping the record the address names), or
 * runs a declared action on the record the address names. An action's button is enabled only when the
 * caller may run it, records may be written, and the address names a record. It asks first, with the
 * action's own sentence, in the shared alert dialog (Cancel, then the action's label), then runs the
 * action and reloads the module's records.
 *
 * PRD-290 §5.6 (US-203): a button whose `open` names a field of the record the page shows opens the room or the
 * board ticket whose id that field holds. The server decides, for this viewer and this record, which such buttons
 * they may open and where each leads (`useModulePageOpens`); a button it leaves out is not drawn, so a person who is
 * not a member of the room never sees its button.
 */
import Link from 'next/link'
import { useState } from 'react'
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { useModulePageOpens } from '@/hooks/use-module-page-opens'
import { useModuleRecord, useRunModuleRecordAction } from '@/hooks/use-module-records'
import { pageHref } from '@/lib/described-pages/address'
import { openHref } from '@/lib/described-pages/opens'
import {
  ACTION_NEEDS_RECORD,
  CANCEL,
  UNREADABLE_RECORDS,
  actionConfirmSentence,
  actionDoneSentence,
  unknownActionSentence,
} from '@/lib/described-pages/labels'
import type { ComponentOf, RecordActionView } from '@/lib/described-pages/types'
import { actionOf, isActionAlreadyApplied, typeOf } from '@/lib/described-pages/values'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { PartNote, useDescribedPage } from './scope'

type ButtonComponent = ComponentOf<'Button'>

function OpenButton({ label, open }: { label: string; open: string }) {
  const { pages, recordId } = useDescribedPage()
  const href = pageHref(pages, open, recordId)
  if (href === null) return <Button variant="outline" disabled>{label}</Button>
  return (
    <Button asChild variant="outline">
      <Link href={href}>{label}</Link>
    </Button>
  )
}

/** A room or ticket button: drawn only when the server says this viewer may open what the record's field names. */
function TargetButton({ id, label }: { id: string; label: string }) {
  const { moduleId, pageId, recordId } = useDescribedPage()
  const opens = useModulePageOpens(moduleId, pageId, recordId)
  const opened = opens.data?.[id]
  if (opened === undefined) return null
  return (
    <Button asChild variant="outline">
      <Link href={openHref(opened)}>{label}</Link>
    </Button>
  )
}

function ActionButton({ label, action, writable }: { label: string; action: RecordActionView; writable: boolean }) {
  const { moduleId, records, recordId } = useDescribedPage()
  const [asking, setAsking] = useState(false)
  const run = useRunModuleRecordAction(moduleId)
  const hasSet = action.set !== undefined && Object.keys(action.set).length > 0
  const canReadTarget = records !== null && typeOf(records, action.type)?.can_read === true
  const currentRecord = useModuleRecord(moduleId, action.type, hasSet && canReadTarget ? recordId : null)
  const alreadyApplied = isActionAlreadyApplied(action, currentRecord.data)
  const enabled = action.can_run && writable && recordId !== null && !alreadyApplied

  if (alreadyApplied && !asking) return null

  const confirm = async () => {
    if (recordId === null) return
    try {
      await run.mutateAsync({ type: action.type, recordId, action: action.name })
      toast.success(actionDoneSentence(action.label))
    } catch (error) {
      toast.error(themeErrorMessage(error))
      throw error
    }
  }

  return (
    <div className="space-y-1">
      <Button type="button" disabled={!enabled} onClick={() => setAsking(true)}>
        {label}
      </Button>
      {recordId === null && <PartNote>{ACTION_NEEDS_RECORD}</PartNote>}
      <DeleteConfirmation
        open={asking}
        onOpenChange={setAsking}
        title={label}
        description={action.confirm ?? actionConfirmSentence(action.label)}
        confirmLabel={action.label}
        cancelLabel={CANCEL}
        destructive={false}
        onConfirm={confirm}
      />
    </div>
  )
}

export function PageButton({ component }: { component: ButtonComponent }) {
  const { records } = useDescribedPage()
  if (typeof component.open === 'string') return <OpenButton label={component.label} open={component.open} />
  if (component.open !== undefined) return <TargetButton id={component.id} label={component.label} />
  if (component.action === undefined) return null
  if (records === null) return <PartNote>{UNREADABLE_RECORDS}</PartNote>
  const action = actionOf(records, component.action)
  if (action === undefined) return <PartNote>{unknownActionSentence(component.action)}</PartNote>
  return <ActionButton label={component.label} action={action} writable={records.writable} />
}
