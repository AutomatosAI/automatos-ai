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
  onWorkspaceChange?: (label: string) => void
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
    const label = labelOf(value)
    // The page redraws when the label it is told changes, and its reads then run under the new workspace's keys.
    // Reading again before that would keep the new workspace's answers under the last one's keys. Two workspaces of
    // one name leave the page as it is, so what is on screen has to be read again here.
    const pageRedraws = label !== labelOf(getAdminWorkspaceOverride() || MINE)
    setAdminWorkspaceOverride(value === MINE ? null : value)
    onWorkspaceChange?.(label)
    queryClient.invalidateQueries({ queryKey: ['unified-analytics'], refetchType: pageRedraws ? 'none' : 'active' })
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
