'use client'

import { useState } from 'react'
import { Pencil, Play, Trash2 } from 'lucide-react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import type { ConnectorConnectionView, InstalledPackView } from './connector-types'
import { ADD_CONNECTOR, NO_CONNECTORS, REMOVE_CONNECTOR_LINE, removeConnectorTitle } from './developer-copy'
import { NoneYet } from './developer-parts'

interface Props {
  packs: InstalledPackView[]
  connections?: ConnectorConnectionView[]
  busy: boolean
  dryRunArgs: string
  onDryRunArgsChange: (value: string) => void
  onDryRun: (pack: InstalledPackView) => void
  onEdit?: (pack: InstalledPackView) => void
  onAttachCredential?: (packName: string, credentialId: number) => Promise<boolean>
  /** Rejects when it was refused, after saying so. */
  onRemove: (name: string) => Promise<void>
  /** Opens the form that adds one; null while it is open. */
  onAdd: (() => void) | null
}

export function isCompatiblePackConnection(
  conn: ConnectorConnectionView,
  pack: Pick<InstalledPackView, 'schema' | 'auth_driver' | 'pack'>,
): boolean {
  if (conn.health === 'disabled' || conn.pack_compatible === false) return false
  if (pack.schema === 'automatos-partner-pack/v2') {
    const rawPack = pack.pack
    const declared = rawPack
      ? (typeof rawPack.auth_driver === 'string' && rawPack.auth_driver.trim() ? rawPack.auth_driver.trim() : null)
      : pack.auth_driver
    return !declared || conn.driver === declared
  }
  return conn.driver === 'generic_api'
}

function PackCredentialChooser({
  pack,
  connections,
  busy,
  onAttach,
}: {
  pack: InstalledPackView
  connections: ConnectorConnectionView[]
  busy: boolean
  onAttach?: (packName: string, credentialId: number) => Promise<boolean>
}) {
  const [picking, setPicking] = useState(false)
  const [chosen, setChosen] = useState('')
  const compatible = connections.filter((c) => isCompatiblePackConnection(c, pack))

  if (!picking) {
    return (
      <span className="inline-flex items-center gap-1.5 text-warning">
        <span>No connection</span>
        {onAttach && (
          <button
            type="button"
            disabled={busy}
            onClick={() => setPicking(true)}
            className="rounded border border-border px-1.5 py-0.5 text-[11px] text-foreground hover:bg-muted"
          >
            Choose
          </button>
        )}
      </span>
    )
  }

  return (
    <span className="inline-flex flex-wrap items-center gap-1.5">
      <select
        aria-label={`Choose connection for ${pack.name}`}
        value={chosen}
        onChange={(e) => setChosen(e.target.value)}
        className="rounded border border-border bg-background px-1.5 py-0.5 text-[11px]"
      >
        <option value="">Select connection…</option>
        {compatible.map((c) => (
          <option key={c.id} value={String(c.id)}>
            {c.name} ({c.driver})
          </option>
        ))}
      </select>
      <button
        type="button"
        disabled={busy || !chosen}
        onClick={() => {
          const cid = Number(chosen)
          if (onAttach && Number.isInteger(cid) && cid > 0) {
            void onAttach(pack.name, cid).then((ok) => {
              if (ok) setPicking(false)
            })
          }
        }}
        className="rounded bg-primary px-2 py-0.5 text-[11px] font-medium text-primary-foreground disabled:opacity-50"
      >
        Save
      </button>
      <button
        type="button"
        onClick={() => setPicking(false)}
        className="rounded border border-border px-1.5 py-0.5 text-[11px] hover:bg-muted"
      >
        Cancel
      </button>
    </span>
  )
}

function PackSubtitle({
  pack,
  connections,
  busy,
  onAttachCredential,
}: {
  pack: InstalledPackView
  connections: ConnectorConnectionView[]
  busy: boolean
  onAttachCredential?: (packName: string, credentialId: number) => Promise<boolean>
}) {
  const isModule = Boolean(pack.module_id)
  const missingCred = pack.credential_missing === true || pack.credential_id === null
  const hasAgentDetails = pack.agent_details !== undefined
  const agentDetails = pack.agent_details ?? []
  const notReaching = pack.not_reaching_agents ?? []

  return (
    <div className="space-y-0.5 text-xs text-muted-foreground">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
        <span>{pack.tools.length} tool(s)</span>
        {isModule ? (
          <span>· From the module {pack.module_name || pack.module_id}</span>
        ) : agentDetails.length > 0 ? (
          <span>· Agents: {agentDetails.map((a) => a.name).join(', ')}</span>
        ) : (
          <span>· {hasAgentDetails ? 0 : pack.agents.length} agent(s) assigned</span>
        )}
        <span>·</span>
        {missingCred ? (
          <PackCredentialChooser
            pack={pack}
            connections={connections}
            busy={busy}
            onAttach={onAttachCredential}
          />
        ) : (
          <span>Connection: {pack.credential_name || `#${pack.credential_id}`}</span>
        )}
      </div>
      {!isModule && notReaching.length > 0 && (
        <div role="status" data-testid={`not-reaching-${pack.name}`} className="font-medium text-warning">
          Not reaching: {notReaching.map((a) => a.name).join(', ')}
        </div>
      )}
    </div>
  )
}

function InstalledPackRow({
  pack,
  connections,
  busy,
  onDryRun,
  onEdit,
  onAttachCredential,
  onRequestRemove,
}: {
  readonly pack: InstalledPackView
  readonly connections: ConnectorConnectionView[]
  readonly busy: boolean
  readonly onDryRun: (pack: InstalledPackView) => void
  readonly onEdit?: (pack: InstalledPackView) => void
  readonly onAttachCredential?: (packName: string, credentialId: number) => Promise<boolean>
  readonly onRequestRemove: (pack: InstalledPackView) => void
}) {
  const isModule = Boolean(pack.module_id)
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2.5">
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <span className="text-sm font-medium">{pack.title}</span>
          <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">
            {pack.schema?.endsWith('/v2') ? 'v2' : 'v1'} · {pack.auth_driver || 'generic_api'}
          </span>
        </div>
        <PackSubtitle pack={pack} connections={connections} busy={busy} onAttachCredential={onAttachCredential} />
      </div>
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={busy}
          onClick={() => onDryRun(pack)}
          className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted"
        >
          <Play className="h-3 w-3" />
          Dry-run Read
        </button>
        {!isModule && onEdit && (
          <button
            type="button"
            disabled={busy}
            onClick={() => onEdit(pack)}
            aria-label={`Edit ${pack.name}`}
            className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted"
          >
            <Pencil className="h-3 w-3" />
            Edit
          </button>
        )}
        {!isModule && (
          <button
            type="button"
            disabled={busy}
            onClick={() => onRequestRemove(pack)}
            aria-label={`Remove ${pack.name}`}
            className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs text-destructive hover:bg-destructive/10"
          >
            <Trash2 className="h-3 w-3" />
          </button>
        )}
      </div>
    </div>
  )
}

export function ConnectorInstalledPacks({
  packs,
  connections = [],
  busy,
  dryRunArgs,
  onDryRunArgsChange,
  onDryRun,
  onEdit,
  onAttachCredential,
  onRemove,
  onAdd,
}: Props) {
  const [removing, setRemoving] = useState<InstalledPackView | null>(null)

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
          Connectors ({packs.length})
        </h3>
        {packs.length > 0 && (
          <input
            type="text"
            aria-label="Dry-run JSON arguments"
            value={dryRunArgs}
            onChange={(e) => onDryRunArgsChange(e.target.value)}
            placeholder='Dry-run args JSON e.g. {"owner":"org","repo":"app"}'
            className="w-full rounded-md border border-border bg-background px-2 py-1 font-mono text-[11px] sm:w-72"
          />
        )}
      </div>
      {packs.length === 0 ? (
        <NoneYet text={NO_CONNECTORS} action={ADD_CONNECTOR} onAdd={onAdd} />
      ) : (
        <div className="space-y-2">
          {packs.map((pack) => (
            <InstalledPackRow
              key={pack.name}
              pack={pack}
              connections={connections}
              busy={busy}
              onDryRun={onDryRun}
              onEdit={onEdit}
              onAttachCredential={onAttachCredential}
              onRequestRemove={setRemoving}
            />
          ))}
        </div>
      )}
      {removing && (
        <DeleteConfirmation
          open
          onOpenChange={(next) => !next && setRemoving(null)}
          title={removeConnectorTitle(removing.title)}
          description={REMOVE_CONNECTOR_LINE}
          confirmLabel="Remove"
          onConfirm={() => onRemove(removing.name)}
        />
      )}
    </div>
  )
}
