'use client'

/**
 * PRD-297 Wave 2 (US-202) — attach a workspace credential to a module's tool pack via
 * `PATCH /api/partner-packs/{name}/credential`, without replacing the module-managed pack JSON.
 */
import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { useWorkspace } from '@/components/workspace-provider'
import { moduleQueryKeys } from '@/hooks/use-modules'
import { apiClient } from '@/lib/api-client'
import type { ModuleWaitingPack } from '@/lib/modules/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

interface ConnectionOption {
  readonly id: number
  readonly name: string
}

interface PackRowProps {
  readonly pack: ModuleWaitingPack
  readonly connections: readonly ConnectionOption[]
  readonly onAttached: () => Promise<void>
}

function PackCredentialRow({ pack, connections, onAttached }: PackRowProps) {
  const [selected, setSelected] = useState('')
  const [saving, setSaving] = useState(false)

  async function handleAttach() {
    const credentialId = Number(selected)
    if (!Number.isInteger(credentialId) || credentialId <= 0) return
    setSaving(true)
    try {
      await apiClient.patch(`/api/partner-packs/${encodeURIComponent(pack.name)}/credential`, {
        credential_id: credentialId,
      })
      toast.success(`Attached credential to ${pack.title}.`)
      await onAttached()
    } catch (error) {
      toast.error(themeErrorMessage(error))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/50 px-3 py-2"
      data-testid={`module-pack-credential-${pack.name}`}
    >
      <span className="text-[13px] font-medium text-foreground">{pack.title}</span>
      <div className="flex items-center gap-2">
        <select
          aria-label={`Credential for ${pack.title}`}
          value={selected}
          onChange={(event) => setSelected(event.target.value)}
          className="h-8 rounded-md border border-border bg-background px-2 text-xs text-foreground"
        >
          <option value="">Choose a credential…</option>
          {connections.map((conn) => (
            <option key={conn.id} value={String(conn.id)}>
              {conn.name}
            </option>
          ))}
        </select>
        <Button size="sm" variant="outline" disabled={!selected || saving} onClick={handleAttach}>
          {saving ? 'Saving…' : 'Attach credential'}
        </Button>
      </div>
    </div>
  )
}

export function ModulePackCredentials({ packs }: { readonly packs: readonly ModuleWaitingPack[] }) {
  const workspaceId = useWorkspace().workspace?.id ?? null
  const queryClient = useQueryClient()
  const [connections, setConnections] = useState<readonly ConnectionOption[]>([])

  useEffect(() => {
    let active = true
    apiClient
      .get<{ connections?: ConnectionOption[] }>('/api/partner-packs/connections')
      .then((res) => {
        if (active) setConnections(res?.connections ?? [])
      })
      .catch(() => {
        if (active) setConnections([])
      })
    return () => {
      active = false
    }
  }, [workspaceId])

  if (packs.length === 0) return null

  const refresh = async () => {
    await queryClient.invalidateQueries({ queryKey: moduleQueryKeys.all(workspaceId) })
  }

  return (
    <div className="flex flex-col gap-2 pb-3" data-testid="module-pack-credentials">
      {packs.map((pack) => (
        <PackCredentialRow key={pack.name} pack={pack} connections={connections} onAttached={refresh} />
      ))}
    </div>
  )
}
