'use client'

/**
 * PRD-288 Wave 1 (US-104) — what switching a module on gives it, shown before anything happens: every
 * scope its key will hold (label and hint from Settings › API keys: the scope route's words, PRD-299 US-204;
 * the bare scope for one it does not know), its permission keys and its parts. With no scopes it says no key
 * is made.
 *
 * PRD-290 §5.2 (US-102) — first, what switching on adds to the workspace: each agent, Playbook and skill the
 * module brings, by kind and name (`row.brings`), with what each carries (`broughtDetails`): an agent's apps,
 * plugins, persona and its own prompt; a skill's agents, and plainly when it is given to Auto.
 */
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import {
  BROUGHT_KIND_LABELS,
  broughtDetails,
  SWITCH_ON_BRINGS_LEAD,
  SWITCH_ON_CONFIRM,
  SWITCH_ON_NO_SCOPES,
  SWITCH_ON_PARTS,
  SWITCH_ON_PERMISSIONS,
  SWITCH_ON_SCOPES_LEAD,
} from '@/lib/modules/labels'
import { ModulePartsList } from '@/components/modules/module-parts-list'
import type { ModuleBrought, ModuleRow } from '@/lib/modules/types'

import { useKeyScopesRead } from '@/components/settings/sections/api-keys/use-key-scopes-read'

import { scopeViews } from './scope-labels'

/** Each scope in words, read from the scope route (the bare scope until it answers, or if it cannot). */
function ScopeItems({ scopes }: { scopes: readonly string[] }) {
  const words = useKeyScopesRead()
  return (
    <ul className="space-y-1.5" data-testid="module-scopes">
      {scopeViews(scopes, words.data).map((view) => (
        <li key={view.scope} data-scope={view.scope} className="text-sm">
          <span className="font-medium text-foreground">{view.label}</span>
          {view.hint && <span className="block text-xs text-muted-foreground">{view.hint}</span>}
        </li>
      ))}
    </ul>
  )
}

function ScopeList({ scopes }: { scopes: readonly string[] }) {
  if (scopes.length === 0) {
    return (
      <p className="text-sm text-muted-foreground" data-testid="module-no-scopes">
        {SWITCH_ON_NO_SCOPES}
      </p>
    )
  }
  return (
    <div className="space-y-2">
      <p className="text-sm font-medium text-foreground">{SWITCH_ON_SCOPES_LEAD}</p>
      <ScopeItems scopes={scopes} />
    </div>
  )
}

function BroughtList({ brings }: { brings: readonly ModuleBrought[] }) {
  if (brings.length === 0) return null
  return (
    <div className="space-y-2">
      <p className="text-sm font-medium text-foreground">{SWITCH_ON_BRINGS_LEAD}</p>
      <ul className="space-y-1" data-testid="module-brings">
        {brings.map((item) => (
          <li key={`${item.kind}:${item.key}`} data-kind={item.kind} className="text-sm">
            <span className="text-xs text-muted-foreground">{BROUGHT_KIND_LABELS[item.kind]}</span>{' '}
            <span className="font-medium text-foreground">{item.name}</span>
            {broughtDetails(item).map((line) => (
              <span key={line} className="block text-xs text-muted-foreground" data-testid="module-brought-detail">
                {line}
              </span>
            ))}
          </li>
        ))}
      </ul>
    </div>
  )
}

function PermissionKeys({ permissions }: { permissions: readonly string[] }) {
  if (permissions.length === 0) return null
  return (
    <div className="space-y-1">
      <p className="text-sm font-medium text-foreground">{SWITCH_ON_PERMISSIONS}</p>
      <ul className="space-y-0.5" data-testid="module-permissions">
        {permissions.map((permission) => (
          <li key={permission} className="truncate font-mono text-xs text-muted-foreground">
            {permission}
          </li>
        ))}
      </ul>
    </div>
  )
}

interface SwitchOnDialogProps {
  /** The module as it was when the person pressed "Switch on"; null closes the dialog. */
  readonly row: ModuleRow | null
  readonly busy: boolean
  readonly onConfirm: () => void
  readonly onClose: () => void
}

export function SwitchOnDialog({ row, busy, onConfirm, onClose }: SwitchOnDialogProps) {
  return (
    <Dialog open={row !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent data-testid="module-switch-on-dialog">
        <DialogHeader>
          <DialogTitle>
            Switch on {row?.name} {row?.version}?
          </DialogTitle>
          <DialogDescription>{row?.description}</DialogDescription>
        </DialogHeader>
        <div className="max-h-[50vh] space-y-4 overflow-y-auto">
          <BroughtList brings={row?.brings ?? []} />
          <ScopeList scopes={row?.scopes ?? []} />
          <PermissionKeys permissions={row?.permissions ?? []} />
          <div className="space-y-1">
            <p className="text-sm font-medium text-foreground">{SWITCH_ON_PARTS}</p>
            <ModulePartsList parts={row?.parts ?? []} />
          </div>
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={onConfirm} disabled={busy}>
            {SWITCH_ON_CONFIRM}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
