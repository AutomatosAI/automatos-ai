'use client'

/**
 * PRD-288 Wave 1 (US-106, D21) — Settings › Modules: every module this install knows, with its state
 * for this workspace and its one action (§4.5).
 *
 * Owners and admins (`workspace:manage`, the rule Settings › Appearance uses) get the actions; every
 * other member sees the list and one line saying who can change it. The role decides which controls
 * show; the server enforces every rule (and the fresh sign-in check) itself.
 *
 * PRD-288 D24, PRD-293 §4.1 — "Add a module" (./add-module.tsx) is not drawn here: a package reaches the whole
 * install, not one workspace, so it is the Modules section's card "For the whole install", which Settings draws
 * for the install's operator beside this tab (components/settings/shell/install-bodies.tsx).
 */
import { Package } from 'lucide-react'

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useWorkspace } from '@/components/workspace-provider'

import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { ModulesList } from './modules-list'

export function ModulesTab() {
  const { workspace } = useWorkspace()
  const canManage = isWorkspaceManager(workspace?.role)

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Package className="h-5 w-5" aria-hidden />
          Modules
        </CardTitle>
        <CardDescription>
          A module adds its own pages and tools to Automatos. Whoever runs this install adds modules; a workspace
          owner or admin switches them on for this workspace.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <ModulesList canManage={canManage} />
      </CardContent>
    </Card>
  )
}
