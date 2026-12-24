import { useState, useEffect, useRef } from 'react'
import { toast } from 'sonner'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import apiClient from '@/lib/api-client'

interface DatabaseSource {
  id: number
  name: string
  dialect: string
  status: string
  tables_count: number
  last_synced: string
  credential_id: number
}

interface QueryResult {
  sql: string
  results: any[]
  validation: any
  execution_time: number
}

interface QueryTemplate {
  id: number
  name: string
  natural_language: string
  category: string
  sql_template: string
  parameters: any[]
  visualization_type: string
}

interface CacheStats {
  schema_cache_hits: number
  schema_cache_misses: number
  query_cache_hits: number
  query_cache_misses: number
  schema_hit_rate: number
  query_hit_rate: number
}

/** The workspace whose databases are shown, and whether it is still being read (never outside a WorkspaceProvider). */
function useShownWorkspace(): { readonly workspaceId: string | null; readonly waiting: boolean } {
  const context = useWorkspaceOptional()
  const workspaceId = context?.workspace?.id ?? null
  return { workspaceId, waiting: context !== null && workspaceId === null && !context.error }
}

/**
 * The workspace's connected databases and its query templates, and the calls on them. They are read once the workspace
 * is known. When the person switches workspace with the page open, the last one's rows go at once and the new one's
 * are read; an answer for the last one that comes late is dropped.
 */
export function useDatabaseKnowledge() {
  const { workspaceId, waiting } = useShownWorkspace()
  const shownWorkspace = useRef(workspaceId)
  const [sources, setSources] = useState<DatabaseSource[]>([])
  const [templates, setTemplates] = useState<QueryTemplate[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Fetch all database sources
  const fetchSources = async () => {
    const askedFor = shownWorkspace.current
    const stillShown = () => shownWorkspace.current === askedFor
    setLoading(true)
    try {
      const data = await apiClient.request<any[]>('/api/knowledge/sources/database/')
      const normalized = (Array.isArray(data) ? data : data?.items || []).map((source: any) => ({
        id: source.id,
        name: source.name,
        dialect: source.dialect,
        status: source.status,
        tables_count: source.schema_tables_count ?? source.tables_count ?? 0,
        last_synced: source.last_introspected ?? source.last_synced ?? 'Never',
        credential_id: source.credential_id ?? null,
      }))
      if (stillShown()) setSources(normalized)
    } catch (err: any) {
      if (!stillShown()) return
      setError(err.message || 'Failed to load database sources')
      toast.error(err.message || 'Failed to load database sources')
    } finally {
      if (stillShown()) setLoading(false)
    }
  }

  // Create a new database source
  const createSource = async (sourceData: {
    name: string
    credential_id: number
    description?: string
  }) => {
    setLoading(true)
    try {
      const result = await apiClient.request('/api/knowledge/sources/database/', {
        method: 'POST',
        body: sourceData,
      })

      toast.success('Database source created successfully')
      await fetchSources()
      return result
    } catch (err: any) {
      setError(err.message || 'Failed to create database source')
      toast.error(err.message || 'Failed to create database source')
      throw err
    } finally {
      setLoading(false)
    }
  }

  // Execute natural language query
  const executeQuery = async (
    sourceId: number,
    naturalLanguageQuery: string,
    options?: {
      validate?: boolean
      use_cache?: boolean
    }
  ): Promise<QueryResult> => {
    setLoading(true)
    try {
      const result = await apiClient.request(`${'/api/knowledge/sources/database'}/${sourceId}/query`, {
        method: 'POST',
        body: {
          source_id: sourceId,
          query: naturalLanguageQuery,
          ...(options || {}),
        },
      })

      toast.success(`Query executed! ${result.row_count || 0} rows returned`)
      return result
    } catch (err: any) {
      setError(err.message || 'Query execution failed')
      toast.error(err.message || 'Query execution failed')
      throw err
    } finally {
      setLoading(false)
    }
  }

  // Sync schema for a database source
  const syncSchema = async (sourceId: number) => {
    setLoading(true)
    try {
      await apiClient.request(`/api/knowledge/sources/database/${sourceId}/introspect`, {
        method: 'POST',
      })
      toast.success('Schema sync started')
      await fetchSources()
    } catch (err: any) {
      setError(err.message || 'Failed to sync schema')
      toast.error(err.message || 'Failed to sync schema')
    } finally {
      setLoading(false)
    }
  }

  // Delete a database source. Throws after saying why, so the question that asked stays open.
  const deleteSource = async (sourceId: number) => {
    setLoading(true)
    try {
      await apiClient.request(`/api/knowledge/sources/database/${sourceId}`, {
        method: 'DELETE',
      })
      toast.success('Database source deleted')
      await fetchSources()
    } catch (err: any) {
      setError(err.message || 'Failed to delete database source')
      toast.error(err.message || 'Failed to delete database source')
      throw err
    } finally {
      setLoading(false)
    }
  }

  // Get schema metadata
  const getSchemaMetadata = async (sourceId: number) => {
    try {
      return await apiClient.request(`/api/knowledge/sources/database/${sourceId}/schema`)
    } catch (err: any) {
      toast.error(err.message || 'Failed to load schema metadata')
      throw err
    }
  }

  // Update semantic layer
  const updateSemanticLayer = async (
    sourceId: number,
    semanticData: {
      metrics: any[]
      dimensions: any[]
    }
  ) => {
    setLoading(true)
    try {
      const result = await apiClient.request(`/api/knowledge/sources/database/${sourceId}/semantic-layer`, {
        method: 'PUT',
        body: semanticData,
      })

      toast.success('Semantic layer updated')
      return result
    } catch (err: any) {
      setError(err.message || 'Failed to update semantic layer')
      toast.error(err.message || 'Failed to update semantic layer')
      throw err
    } finally {
      setLoading(false)
    }
  }

  // Fetch query templates
  const fetchTemplates = async (dialect?: string) => {
    const askedFor = shownWorkspace.current
    try {
      const url = dialect 
        ? `/api/knowledge/sources/database/templates/list?dialect=${dialect}`
        : '/api/knowledge/sources/database/templates/list'

      const data = await apiClient.request(url)
      if (shownWorkspace.current === askedFor) setTemplates(data)
      return data
    } catch (err: any) {
      if (shownWorkspace.current === askedFor) toast.error(err.message || 'Failed to load query templates')
      throw err
    }
  }

  // Execute a query template
  const executeTemplate = async (
    templateId: number,
    sourceId: number,
    parameters: Record<string, any>
  ) => {
    setLoading(true)
    try {
      const result = await apiClient.request(`/api/knowledge/sources/database/templates/${templateId}/execute`, {
        method: 'POST',
        body: {
          source_id: sourceId,
          parameters,
        },
      })

      toast.success('Template executed successfully')
      return result
    } catch (err: any) {
      setError(err.message || 'Failed to execute template')
      toast.error(err.message || 'Failed to execute template')
      throw err
    } finally {
      setLoading(false)
    }
  }

  // Get cache statistics
  const getCacheStats = async (): Promise<CacheStats> => {
    try {
      return await apiClient.request('/api/knowledge/sources/database/cache/stats')
    } catch (err) {
      console.error('Failed to load cache stats:', err)
      return {
        schema_cache_hits: 0,
        schema_cache_misses: 0,
        query_cache_hits: 0,
        query_cache_misses: 0,
        schema_hit_rate: 0,
        query_hit_rate: 0
      }
    }
  }

  // Read the workspace's databases once it is known, and again for each workspace switched to
  useEffect(() => {
    if (waiting) return
    if (shownWorkspace.current !== workspaceId) {
      shownWorkspace.current = workspaceId
      setSources([])
      setTemplates([])
      setError(null)
    }
    fetchSources()
    // It has said so itself when it fails
    fetchTemplates().catch(() => undefined)
  }, [workspaceId, waiting])

  return {
    sources,
    templates,
    loading: loading || waiting,
    error,
    
    // Actions
    fetchSources,
    createSource,
    deleteSource,
    executeQuery,
    syncSchema,
    getSchemaMetadata,
    updateSemanticLayer,
    fetchTemplates,
    executeTemplate,
    getCacheStats,
    
    // Utilities
    clearError: () => setError(null)
  }
}
