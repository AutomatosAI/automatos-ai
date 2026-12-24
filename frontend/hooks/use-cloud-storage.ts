import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'

interface CloudConnection {
  id: number
  app_name: string
  status: string
  connected_at?: string
  sync_enabled: boolean
  total_documents_synced: number
  last_successful_sync?: string
  root_folder_path?: string
}

interface CloudFolder {
  name: string
  path: string
  has_children: boolean
}

interface CloudFile {
  external_file_id: string
  name: string
  path: string
  mime_type?: string
  size?: number
  modified_at?: string
  is_synced: boolean
  sync_status: 'pending' | 'syncing' | 'synced' | 'error'
  chunk_count: number
  last_synced_at?: string
}

interface SyncJobResponse {
  job_id: number
  status: string
  message: string
}

// Get all cloud storage connections
export function useCloudConnections() {
  return useQuery<CloudConnection[]>({
    queryKey: ['cloud-connections'],
    queryFn: async () => {
      console.log('[useCloudConnections] Fetching connections...')
      const response = await apiClient.get('/api/cloud-documents/connections')
      console.log('[useCloudConnections] Response:', response)
      return response
    },
    staleTime: 30000 // 30 seconds
  })
}

// Get folders at a specific path
export function useCloudFolders(connectionId: number | null, path: string = '/') {
  return useQuery<CloudFolder[]>({
    queryKey: ['cloud-folders', connectionId, path],
    queryFn: async () => {
      if (!connectionId) return []
      const params = new URLSearchParams({ path })
      const response = await apiClient.get(
        `/api/cloud-documents/connections/${connectionId}/folders?${params}`
      )
      return response
    },
    enabled: connectionId !== null,
    staleTime: 60000 // 1 minute
  })
}

// Get files at a specific path
export function useCloudFiles(
  connectionId: number | null,
  path: string = '/',
  recursive: boolean = false
) {
  return useQuery<CloudFile[]>({
    queryKey: ['cloud-files', connectionId, path, recursive],
    queryFn: async () => {
      if (!connectionId) return []
      const params = new URLSearchParams({ path, recursive: String(recursive) })
      const response = await apiClient.get(
        `/api/cloud-documents/connections/${connectionId}/files?${params}`
      )
      return response
    },
    enabled: connectionId !== null,
    staleTime: 30000 // 30 seconds
  })
}

// Select root folder for syncing
export function useSelectRootFolder() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ connectionId, rootFolderPath }: {
      connectionId: number
      rootFolderPath: string
    }) => {
      const response = await apiClient.post(
        `/api/cloud-documents/connections/${connectionId}/select-folder`,
        { root_folder_path: rootFolderPath }
      )
      return response
    },
    onSuccess: () => {
      // Invalidate connections to refresh root folder info
      queryClient.invalidateQueries({ queryKey: ['cloud-connections'] })
    }
  })
}

// Trigger sync for a connection
export function useTriggerSync() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async (connectionId: number) => {
      const response = await apiClient.post<SyncJobResponse>(
        `/api/cloud-documents/connections/${connectionId}/sync`
      )
      return response
    },
    onSuccess: (_, connectionId) => {
      // Invalidate files and connections to show updated sync status
      queryClient.invalidateQueries({ queryKey: ['cloud-files', connectionId] })
      queryClient.invalidateQueries({ queryKey: ['cloud-connections'] })
    }
  })
}
