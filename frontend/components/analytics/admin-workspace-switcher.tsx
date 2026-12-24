'use client'

import { useEffect, useCallback, useMemo } from 'react'
import { Building } from 'lucide-react'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useQueryClient } from '@tanstack/react-query'
import { useSystemRole } from '@/contexts/role-context'
import { setAdminWorkspaceOverride, getAdminWorkspaceOverride } from '@/lib/api-client'
import { useAdminWorkspaceAnalytics } from '@/hooks/use-unified-analytics'

const MINE = 'mine'
const EVERY = '__all__'
const MY_WORKSPACE = 'My Workspace'

interface Props {
  /** Told of every switch: the picked workspace's id (null for the person's own) and its name. A page that shows
   *  analytics has to redraw on it: that is what reads the picked workspace's figures. */
  onWorkspaceChange: (id: string | null, label: string) => void
}

export function AdminWorkspaceSwitcher({ onWorkspaceChange }: Props) {
  // /api/admin/analytics/dashboard is strictly super_admin-only (core/auth/super_admin.py).
  // Enterprise install admins carry system_role='admin', so skip fetching and rendering for them.
  const { isSuperAdmin } = useSystemRole()
  const queryClient = useQueryClient()
  const { data } = useAdminWorkspaceAnalytics(30, { enabled: isSuperAdmin })
  const current = getAdminWorkspaceOverride() || MINE

  const workspaces = useMemo(() => data?.workspaces ?? [], [data?.workspaces])

  const labelOf = useCallback((value: string): string => {
    if (value === MINE) return MY_WORKSPACE
    if (value === EVERY) return 'All Workspaces'
    return workspaces.find((ws: any) => ws.id === value)?.name || value
  }, [workspaces])

  const handleChange = useCallback((value: string) => {
    const id = value === MINE ? null : value
    setAdminWorkspaceOverride(id)
    onWorkspaceChange(id, labelOf(value))
    // Marked stale, not read again here: the page redraws for the switch, and its reads then run under the new
    // workspace's keys. A read before that would keep the new workspace's answers under the last one's keys.
    queryClient.invalidateQueries({ queryKey: ['unified-analytics'], refetchType: 'none' })
  }, [queryClient, labelOf, onWorkspaceChange])

  // Reset override on unmount (leaving analytics page)
  useEffect(() => {
    return () => {
      setAdminWorkspaceOverride(null)
    }
  }, [])

  if (!isSuperAdmin) return null

  return (
    <Select value={current} onValueChange={handleChange}>
      <SelectTrigger aria-label="Select workspace" className="w-44 bg-secondary/50">
        <Building className="w-3.5 h-3.5 mr-1.5 text-muted-foreground" aria-hidden="true" />
        <SelectValue placeholder={MY_WORKSPACE} />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={MINE}>{MY_WORKSPACE}</SelectItem>
        <SelectItem value={EVERY}>All Workspaces</SelectItem>
        {workspaces
          .filter((ws: any) => ws.id !== 'current')
          .map((ws: any) => (
            <SelectItem key={ws.id} value={ws.id}>
              {ws.name}
            </SelectItem>
          ))}
      </SelectContent>
    </Select>
  )
}
