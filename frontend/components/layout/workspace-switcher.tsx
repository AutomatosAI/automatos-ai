'use client'

import { useEffect, useRef, useState } from 'react'
import { Check, ChevronsUpDown } from 'lucide-react'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'

export interface ListedWorkspace {
  readonly id: string
  readonly name: string
  readonly role: string
  readonly is_personal?: boolean
  readonly current?: boolean
}

export interface WorkspaceSwitcherProps {
  readonly workspaceName: string
  readonly workspaceMark: string
  readonly collapsed: boolean
}

/** Static `.sh-ws-card` identity pill (rendered when solo or outside WorkspaceProvider). */
function StaticWorkspaceCard({ workspaceName, workspaceMark, collapsed }: WorkspaceSwitcherProps) {
  return (
    <div className="sh-ws-card" role="group" aria-label="Current workspace">
      <span className="sh-mk">{workspaceMark}</span>
      {!collapsed && (
        <div style={{ flex: 1, minWidth: 0, textAlign: 'left' }}>
          <div className="sh-nm">{workspaceName}</div>
        </div>
      )}
    </div>
  )
}

function useAvailableWorkspaces(activeId: string | undefined, reloadTick: number): readonly ListedWorkspace[] {
  const [items, setItems] = useState<readonly ListedWorkspace[]>([])

  useEffect(() => {
    if (!activeId) {
      setItems([])
      return
    }
    if (typeof apiClient?.request !== 'function') return
    let cancelled = false
    try {
      Promise.resolve(apiClient.request<{ workspaces?: ListedWorkspace[] }>('/api/workspaces'))
        .then((res) => {
          if (!cancelled && Array.isArray(res?.workspaces)) setItems(res.workspaces)
        })
        .catch(() => {
          // Keep the static workspace card when the list cannot be fetched.
        })
    } catch {
      // Keep the static workspace card when the client is unavailable in tests.
    }
    return () => {
      cancelled = true
    }
  }, [activeId, reloadTick])

  return items
}

interface WorkspaceDropdownListProps {
  readonly items: readonly ListedWorkspace[]
  readonly activeId: string
  readonly collapsed: boolean
  readonly onSelect: (ws: ListedWorkspace) => void
  readonly onClose: () => void
}

function WorkspaceDropdownList({ items, activeId, collapsed, onSelect, onClose }: WorkspaceDropdownListProps) {
  const listRef = useRef<HTMLDivElement>(null)
  const positionClass = collapsed
    ? 'left-full top-0 ml-2 w-56'
    : 'left-2 right-2 top-full mt-1'

  useEffect(() => {
    const first = listRef.current?.querySelector<HTMLButtonElement>('[role="option"][aria-selected="true"]')
      ?? listRef.current?.querySelector<HTMLButtonElement>('[role="option"]')
    first?.focus()
  }, [])

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const buttons = Array.from(listRef.current?.querySelectorAll<HTMLButtonElement>('[role="option"]') ?? [])
    if (buttons.length === 0) return
    const idx = buttons.indexOf(document.activeElement as HTMLButtonElement)
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      buttons[(idx + 1) % buttons.length]?.focus()
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      const prevIdx = idx <= 0 ? buttons.length - 1 : idx - 1
      buttons[prevIdx]?.focus()
    } else if (e.key === 'Tab') {
      onClose()
    }
  }

  return (
    <div
      ref={listRef}
      role="listbox"
      tabIndex={-1}
      aria-label="Available workspaces"
      data-testid="workspace-switcher-list"
      onKeyDown={handleKeyDown}
      className={`absolute ${positionClass} z-50 rounded-md border border-border bg-popover p-1 shadow-md`}
    >
      {items.map((ws) => {
        const isCurrent = ws.id === activeId
        return (
          <button
            key={ws.id}
            type="button"
            role="option"
            aria-selected={isCurrent}
            data-testid={`workspace-option-${ws.id}`}
            onClick={() => onSelect(ws)}
            className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-xs hover:bg-accent"
          >
            <span className="min-w-0 flex-1 truncate font-medium text-foreground">{ws.name}</span>
            <span className="shrink-0 text-[10px] uppercase text-muted-foreground">{ws.role}</span>
            {isCurrent && <Check className="h-3.5 w-3.5 shrink-0 text-primary" aria-hidden />}
          </button>
        )
      })}
    </div>
  )
}

/**
 * PRD-304 Wave 1 — compact StudioSidebar workspace switcher.
 *
 * Keeps the static `.sh-ws-card` when the user belongs to a single workspace (or
 * outside WorkspaceProvider). When `GET /api/workspaces` returns 2+ workspaces,
 * opens an accessible switcher that updates `localStorage.last_active_workspace`,
 * invalidates React Query caches, and refreshes the active workspace context.
 */
export function WorkspaceSwitcher({ workspaceName, workspaceMark, collapsed }: WorkspaceSwitcherProps) {
  const ctx = useWorkspaceOptional()
  const activeId = ctx?.workspace?.id
  const [reloadTick, setReloadTick] = useState(0)
  const items = useAvailableWorkspaces(activeId, reloadTick)
  const [open, setOpen] = useState(false)
  const [switchError, setSwitchError] = useState<string | null>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) setOpen(false)
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false)
        triggerRef.current?.focus()
      }
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  if (!activeId || items.length < 2) {
    return <StaticWorkspaceCard workspaceName={workspaceName} workspaceMark={workspaceMark} collapsed={collapsed} />
  }

  const handleSelect = async (next: ListedWorkspace) => {
    setOpen(false)
    setSwitchError(null)
    triggerRef.current?.focus()
    if (next.id === activeId) return
    if (ctx?.switchWorkspace) {
      let ok = false
      try {
        ok = (await ctx.switchWorkspace(next.id)) !== false
      } catch {
        ok = false
      }
      if (!ok) {
        setSwitchError('Could not switch workspace.')
        setReloadTick((n) => n + 1)
      }
      return
    }
    try {
      localStorage.setItem('last_active_workspace', next.id)
    } catch {
      // Ignore blocked storage environments.
    }
    void ctx?.refreshWorkspace()
  }

  return (
    <div ref={containerRef} className="relative">
      <button
        ref={triggerRef}
        type="button"
        className="sh-ws-card w-full cursor-pointer"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`Switch workspace (${workspaceName})`}
        title={switchError ?? workspaceName}
        data-testid="workspace-switcher-trigger"
        onClick={() => {
          setSwitchError(null)
          setOpen((prev) => !prev)
        }}
      >
        <span className="sh-mk">{workspaceMark}</span>
        {!collapsed && (
          <>
            <div style={{ flex: 1, minWidth: 0, textAlign: 'left' }}>
              <div className="sh-nm">{workspaceName}</div>
            </div>
            <ChevronsUpDown className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
          </>
        )}
      </button>
      {switchError && !collapsed && (
        <p role="alert" data-testid="workspace-switch-error" className="px-2 pt-1 text-[11px] text-destructive">
          {switchError}
        </p>
      )}
      {open && (
        <WorkspaceDropdownList
          items={items}
          activeId={activeId}
          collapsed={collapsed}
          onSelect={(ws) => void handleSelect(ws)}
          onClose={() => setOpen(false)}
        />
      )}
    </div>
  )
}
