/**
 * PRD-301 §4.7, §4.8 (US-302, US-304) — Studio's look, read and written through apiClient.
 *
 * `useStudioLook` reads GET /api/themes/studio-look (the workspace look and its locks, the person's fields, the
 * presets, the font list, the resolved look). The two writes replace the person's layer
 * (PUT /api/themes/studio-look/mine) and the workspace look with its locks (PUT /api/themes/studio-look/workspace,
 * `workspace:manage` on the server). Each one, once it lands, reads STUDIO_LOOK_QUERY_KEY again, which also covers
 * the resolved look the page paints from, so the page repaints after every save.
 *
 * A 422 names what failed, field by field (`{detail, errors}`, each error its path and, for contrast, the pair):
 * the write rejects as any refusal does (its sentence is the server's `detail`), and `errors` holds the errors
 * so the editor shows each at its field.
 */
import { useCallback } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import type { PutMyStudioLook, PutWorkspaceStudioLook, StudioLookError, StudioLookState } from '@/lib/studio-look/contract'
import { STUDIO_LOOK_QUERY_KEY } from '@/lib/studio-look/query-keys'

/** The status a look the server's check refused comes back with. */
export const LOOK_REFUSED_STATUS = 422

const NO_ERRORS: readonly StudioLookError[] = []

export function useStudioLook() {
  return useQuery({ queryKey: STUDIO_LOOK_QUERY_KEY, queryFn: () => apiClient.getStudioLook() })
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
  return typeof value === 'object' && value !== null
}

function isLookError(value: unknown): value is StudioLookError {
  return isRecord(value) && typeof value.code === 'string' && typeof value.path === 'string' && typeof value.message === 'string'
}

/** The 422's errors, read from its body (`errors`, or `detail.errors`); none for any other failure. */
export function studioLookErrorsOf(error: unknown): readonly StudioLookError[] {
  if (!isRecord(error) || error.status !== LOOK_REFUSED_STATUS || !isRecord(error.body)) return NO_ERRORS
  return listedErrors(error.body).filter(isLookError)
}

function listedErrors(body: Readonly<Record<string, unknown>>): readonly unknown[] {
  if (Array.isArray(body.errors)) return body.errors
  const { detail } = body
  return isRecord(detail) && Array.isArray(detail.errors) ? detail.errors : []
}

export interface StudioLookWrite<Body> {
  /** Stores the body; rejects with the server's refusal (its `status` and sentence). */
  readonly save: (body: Body) => Promise<void>
  /** The last refusal's errors, field by field; empty after a save that worked. */
  readonly errors: readonly StudioLookError[]
}

function useStudioLookWrite<Body>(put: (body: Body) => Promise<StudioLookState>): StudioLookWrite<Body> {
  const queryClient = useQueryClient()
  const mutation = useMutation({
    mutationFn: put,
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: STUDIO_LOOK_QUERY_KEY })
    },
  })
  const { mutateAsync } = mutation
  const save = useCallback(async (body: Body) => { await mutateAsync(body) }, [mutateAsync])
  return { save, errors: mutation.error ? studioLookErrorsOf(mutation.error) : NO_ERRORS }
}

/** PUT /api/themes/studio-look/mine: the person's fields and saved looks. */
export function useSaveMyStudioLook(): StudioLookWrite<PutMyStudioLook> {
  return useStudioLookWrite((body: PutMyStudioLook) => apiClient.putMyStudioLook(body))
}

/** PUT /api/themes/studio-look/workspace: the workspace look and its locks (owners and admins). */
export function useSaveWorkspaceStudioLook(): StudioLookWrite<PutWorkspaceStudioLook> {
  return useStudioLookWrite((body: PutWorkspaceStudioLook) => apiClient.putWorkspaceStudioLook(body))
}
