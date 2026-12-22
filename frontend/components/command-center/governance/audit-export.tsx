'use client'

/** PRD-313 US-302 — evidence to hand over: a zip file with the log of the chosen dates, and a script that checks it. */
import { useState } from 'react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { apiClient } from '@/lib/api-client'
import type { ApiHttpError } from '@/lib/api-client'
import { downloadBlob } from '@/lib/download-text'
import { dayEdge, nextDay } from './audit-words'

interface AuditExportProps {
  /** The first and last day the log is narrowed to; without them, the whole log. */
  readonly from: string
  readonly to: string
}

// What the server says of these is meant for the reader: too many rows, or a check that is running.
const SAID_BY_THE_SERVER: readonly number[] = [409, 413, 422]
const FAILED = 'Could not export the audit log.'

function whyNot(error: unknown): string {
  const { status, message } = (error ?? {}) as Partial<ApiHttpError>
  return status !== undefined && SAID_BY_THE_SERVER.includes(status) && message ? message : FAILED
}

export const EXPORT = 'Export evidence'
const EXPLAINED = 'A zip file with the rows of the chosen dates, whatever else is filtered, and a script that checks them'

export function AuditExport({ from, to }: AuditExportProps) {
  const [working, setWorking] = useState(false)

  const save = async () => {
    setWorking(true)
    try {
      const file = await apiClient.exportAuditLog({ since: dayEdge(from, 'start'), until: dayEdge(nextDay(to), 'start') })
      downloadBlob(`audit-log-${to || new Date().toISOString().slice(0, 10)}.zip`, file)
      toast.success('The export holds personal data. Keep it safe.')
    } catch (error) {
      toast.error(whyNot(error))
    } finally {
      setWorking(false)
    }
  }

  return (
    <Button type="button" size="sm" variant="outline" disabled={working} title={EXPLAINED} onClick={save}>
      {working ? 'Exporting…' : EXPORT}
    </Button>
  )
}
