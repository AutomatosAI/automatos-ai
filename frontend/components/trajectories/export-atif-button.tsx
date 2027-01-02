'use client'

import { useState } from 'react'
import { Download } from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import {
  downloadMissionTrajectory,
  downloadPdlcChangeTrajectory,
} from '@/lib/api/trajectories'

interface ExportAtifButtonProps {
  readonly kind: 'mission' | 'pdlc-change'
  readonly targetId: string
  readonly className?: string
}

export function ExportAtifButton({ kind, targetId, className }: ExportAtifButtonProps) {
  const [busy, setBusy] = useState(false)

  async function handleExport() {
    if (!targetId || busy) return
    setBusy(true)
    try {
      if (kind === 'mission') {
        await downloadMissionTrajectory(targetId)
      } else {
        await downloadPdlcChangeTrajectory(targetId)
      }
      toast.success('ATIF v2.0 trajectory downloaded')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Unable to export trajectory')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Button
      type="button"
      variant="outline"
      size="sm"
      disabled={busy || !targetId}
      onClick={() => void handleExport()}
      className={className}
    >
      <Download className="w-3.5 h-3.5 mr-1.5" aria-hidden="true" />
      {busy ? 'Exporting…' : 'Export ATIF v2.0'}
    </Button>
  )
}
