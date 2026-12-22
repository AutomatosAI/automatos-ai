'use client'

/**
 * Marketplace API hooks for agent marketplace functionality
 * Provides React Query integration for marketplace operations
 */

import { useInfiniteQuery, useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { apiClient } from '@/lib/api-client'
import { refreshCloudUpdates } from '@/hooks/use-cloud-items'
import { useMarketplaceAccess } from '@/components/marketplace/access/marketplace-access'

// Query keys for React Query
export const marketplaceQueryKeys = {
  items: (filters?: any) => ['marketplace', 'items', filters] as const,
  count: (filters: { type: string; search?: string }) => ['marketplace', 'items', 'count', filters] as const,
  featured: ['marketplace', 'featured'] as const,
  updates: ['marketplace', 'updates'] as const,
}

// Marketplace item interface
export interface MarketplaceItem {
  id: number
  type: string
  name: string
  description: string
  creator_name: string | null  // a display name; null when the creator has none
  icon?: string
  category?: string
  tags: string[]
  install_count: number
  is_featured: boolean
  version: string
  metadata: Record<string, any>
  created_at: string
  updated_at: string
  dependencies?: Record<string, any>
}

export interface SubmitToMarketplaceRequest {
  item_type: string
  name?: string
  description?: string
  category?: string
  tags?: string[]
  metadata: {
    agent_id: number
    icon?: string
  }
}

export interface SubmitToMarketplaceResponse {
  success: boolean
  message: string
  item_id: number
  auto_approved: boolean
}

/**
 * Hook to submit an agent to the marketplace
 */
export function useSubmitToMarketplace() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async (request: SubmitToMarketplaceRequest) => {
      const response = await apiClient.submitToMarketplace(request)
      return response as SubmitToMarketplaceResponse
    },
    onSuccess: (data) => {
      // Invalidate relevant queries
      queryClient.invalidateQueries({ queryKey: marketplaceQueryKeys.items() })
      queryClient.invalidateQueries({ queryKey: marketplaceQueryKeys.featured })

      // Show success message
      if (data.auto_approved) {
        toast.success('Agent published to marketplace!', {
          description: 'Your agent is now available in the marketplace.'
        })
      } else {
        toast.success('Agent submitted for approval!', {
          description: 'Your agent will be reviewed before appearing in the marketplace.'
        })
      }
    },
    onError: (error: any) => {
      toast.error('Failed to submit agent', {
        description: error?.message || 'An error occurred while submitting to the marketplace.'
      })
      console.error('Marketplace submission error:', error)
    }
  })
}

interface MarketplaceItemPagesQuery {
  /** The tab's own part of the query key, for what invalidates it. */
  queryKey?: readonly unknown[]
  type: string
  search?: string
  pageSize: number
  // Left out, the app's own defaults apply
  staleTime?: number
  retry?: boolean
}

/**
 * One type's marketplace items, a page at a time (PRD-315 3.8), and how many there are in all. The list pages by
 * offset without a total, so a full page means there may be more; the total is its own read, and a list whose total
 * could not be read says how many it shows and no more.
 */
export function useMarketplaceItemPages({ queryKey, type, search, pageSize, ...options }: MarketplaceItemPagesQuery) {
  const { source } = useMarketplaceAccess() // signed out on SaaS: the public reads (PRD-270 §5.7)
  const filters = { type, search, limit: pageSize }
  const query = useInfiniteQuery({
    queryKey: [...(queryKey ?? marketplaceQueryKeys.items(filters)), source.kind],
    queryFn: ({ pageParam = 0 }) => source.items({ ...filters, offset: Number(pageParam) }),
    getNextPageParam: (last, pages) => (last.length === pageSize ? pages.length * pageSize : undefined),
    ...options,
  })
  const count = useQuery({
    queryKey: [...marketplaceQueryKeys.count({ type, search }), source.kind],
    queryFn: () => source.counts({ type, search }),
    enabled: Boolean(query.hasNextPage),
    ...options,
  })
  return {
    items: query.data?.pages.flat() ?? [],
    total: count.data?.totalItems,
    isLoading: query.isLoading,
    isError: query.isError && query.data === undefined,
    isFetching: query.isFetching,
    refetch: query.refetch,
    hasMore: Boolean(query.hasNextPage),
    loadingMore: query.isFetchingNextPage,
    showMore: async () => {
      const next = await query.fetchNextPage()
      if (next.isError) toast.error('Could not load more from the Marketplace')
    },
  }
}

/**
 * Hook to get featured marketplace items
 */
export function useFeaturedItems(limit: number = 8) {
  const { source } = useMarketplaceAccess()
  return useQuery({
    queryKey: [...marketplaceQueryKeys.featured, source.kind],
    queryFn: () => source.featured(limit),
    staleTime: 1000 * 60 * 10, // 10 minutes
  })
}

/**
 * Hook to install a marketplace item
 */
export function useInstallMarketplaceItem() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async (itemId: number) => {
      return await apiClient.installMarketplaceItem(itemId)
    },
    onSuccess: (data) => {
      // Invalidate agents list to show the new cloned agent
      queryClient.invalidateQueries({ queryKey: ['agents'] })
      // Cascade installs tools + models to workspace — refresh caches so agent config sees them
      queryClient.invalidateQueries({ queryKey: ['tools'] })
      queryClient.invalidateQueries({ queryKey: ['workspace-models'] })
      // PRD-270 US-270-14e: a new copy of an Automatos Cloud agent may clear its update notice
      void refreshCloudUpdates(queryClient)

      toast.success('Agent installed successfully!', {
        description: data.message || 'The agent has been added to your workspace.'
      })
    },
    onError: (error: any) => {
      toast.error('Failed to install agent', {
        description: error?.message || 'An error occurred while installing the agent.'
      })
      console.error('Installation error:', error)
    }
  })
}

/**
 * Hook to toggle featured status on a marketplace item (admin only)
 */
export function useToggleFeatured() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async (item: { id: number; type: string }) => {
      return await apiClient.toggleMarketplaceFeatured(item.id, item.type)
    },
    onSuccess: (data: any) => {
      queryClient.invalidateQueries({ queryKey: marketplaceQueryKeys.items() })
      queryClient.invalidateQueries({ queryKey: marketplaceQueryKeys.featured })
      toast.success(data.is_featured ? 'Item featured' : 'Item unfeatured')
    },
    onError: (error: any) => {
      toast.error('Failed to toggle featured', {
        description: error?.message || 'An error occurred.'
      })
    }
  })
}

/**
 * Hook to check for marketplace updates
 */
export function useMarketplaceUpdates() {
  return useQuery({
    queryKey: marketplaceQueryKeys.updates,
    queryFn: () => apiClient.checkMarketplaceUpdates(),
    staleTime: 1000 * 60 * 15, // 15 minutes
    refetchOnWindowFocus: false,
  })
}
