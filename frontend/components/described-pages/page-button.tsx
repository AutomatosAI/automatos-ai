'use client'

/**
 * PRD-288 §11.4 (D38) — `Button`: opens a page of the module (keeping the record the address names), or
 * runs a declared action on the record the address names. An action's button is enabled only when the
 * caller may run it, records may be written, and the address names a record. It asks first, with the
 * action's own sentence, in the shared alert dialog (Cancel, then the action's label), then runs the
 * action and reloads the module's records.
 */
import Link from 'next/link'
import { useState } from 'react'
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { useRunModuleRecordAction } from '@/hooks/use-module-records'
import { pageHref } from '@/lib/described-pages/address'
import {
  ACTION_NEEDS_RECORD,
  CANCEL,
  UNREADABLE_RECORDS,
  actionConfirmSentence,
  actionDoneSentence,
  unknownActionSentence,
} from '@/lib/described-pages/labels'
import type { ComponentOf, RecordActionView } from '@/lib/described-pages/types'
import { actionOf } from '@/lib/described-pages/values'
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

function ActionButton({ label, action, writable }: { label: string; action: RecordActionView; writable: boolean }) {
  const { moduleId, recordId } = useDescribedPage()
  const [asking, setAsking] = useState(false)
  const run = useRunModuleRecordAction(moduleId)
  const enabled = action.can_run && writable && recordId !== null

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
  if (component.open !== undefined) return <OpenButton label={component.label} open={component.open} />
  if (component.action === undefined) return null
  if (records === null) return <PartNote>{UNREADABLE_RECORDS}</PartNote>
  const action = actionOf(records, component.action)
  if (action === undefined) return <PartNote>{unknownActionSentence(component.action)}</PartNote>
  return <ActionButton label={component.label} action={action} writable={records.writable} />
}
