/**
 * Enhanced Document API hooks for React Query integration
 * Provides auto-caching, retries, and fallback data
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { logger } from '../lib/logger'
import apiClient from '../lib/api-client'
import { uploadOutcome } from '../lib/upload-outcome'

// Document query keys for consistent caching
export const documentQueryKeys = {
  documents: ['documents'],
  document: (id: string) => ['documents', id],
  documentStats: ['documents', 'stats'],
}

// PRD-157 S6: the FALLBACK_DATA placebo (fake "Example Document 1.pdf" et al.)
// was removed. On API failure the hooks now surface the real error/empty state
// instead of pretending documents, stats and a queue exist.

// Common error handler for mutations
const handleApiError = (error: any, message = 'API request failed'): void => {
  logger.error(message, error)
  toast.error(message)
}

/**
 * Get all documents. PRD-158 S3: optional server-side team filter.
 */
export function useDocuments(team?: string) {
  return useQuery({
    queryKey: [...documentQueryKeys.documents, team ?? null],
    queryFn: () => apiClient.getDocuments(team),
    retry: 2,
    staleTime: 30000,
    onError: (error) => handleApiError(error, 'Failed to load documents')
  })
}

/**
 * Get document statistics
 */
export function useDocumentStats() {
  return useQuery({
    queryKey: documentQueryKeys.documentStats,
    queryFn: () => apiClient.getDocumentAnalytics(),
    retry: 2,
    staleTime: 60000,
    onError: (error) => handleApiError(error, 'Failed to load document statistics')
  })
}

// MUTATIONS

/**
 * Upload a document
 */
export function useUploadDocument() {
  const queryClient = useQueryClient()
  
  return useMutation({
    mutationFn: (data: { file: File, metadata?: any }) => {
      console.log('[useUploadDocument] Starting mutation with:', data)
      return apiClient.uploadDocument(data.file, data.metadata)
    },
    onSuccess: (response) => {
      console.log('[useUploadDocument] SUCCESS! Response:', response)
      // F087: a replacement, a duplicate and a failed pipeline each say so
      const { ok, text } = uploadOutcome(response)
      if (ok) toast.success(text)
      else toast.error(text)
      queryClient.invalidateQueries({ queryKey: documentQueryKeys.documents })
      queryClient.invalidateQueries({ queryKey: documentQueryKeys.documentStats })
    },
    onError: (error: any) => {
      console.error('[useUploadDocument] ERROR:', error)
      handleApiError(error, 'Failed to upload document')
    }
  })
}

/**
 * Delete document
 */
export function useDeleteDocument() {
  const queryClient = useQueryClient()
  
  return useMutation({
    mutationFn: (id: string) => {
      return apiClient.deleteDocument(id)
    },
    onSuccess: (_, id) => {
      toast.success('Document deleted successfully')
      queryClient.invalidateQueries({ queryKey: documentQueryKeys.documents })
      queryClient.invalidateQueries({ queryKey: documentQueryKeys.documentStats })
      queryClient.removeQueries({ queryKey: documentQueryKeys.document(id) })
    },
    onError: (error) => handleApiError(error, 'Failed to delete document')
  })
}

/**
 * Start processing a document
 */
export function useStartProcessing() {
  const queryClient = useQueryClient()
  
  return useMutation({
    mutationFn: (documentId: string) => apiClient.processDocument(documentId),
    onSuccess: (_, documentId) => {
      toast.success('Document processing started')
      queryClient.invalidateQueries({ queryKey: documentQueryKeys.document(documentId) })
    },
    onError: (error) => handleApiError(error, 'Failed to start document processing')
  })
}
