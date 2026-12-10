'use client'

/**
 * PRD-297 Wave 3 (US-301, §5.6) — React Query hooks for reading, saving, and resetting a module room kind's crew.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { getRoomKindCrew, listRoomKinds, resetRoomKindCrew, updateRoomKindCrew } from '@/lib/rooms/api'
import { roomErrorMessage } from '@/lib/rooms/errors'
import type { RoomKindCrewDetail, RoomKindOption, UpdateRoomKindCrewInput, UpdateRoomKindCrewResult } from '@/lib/rooms/types'
import { roomsQueryKeys } from './use-rooms'

const CREW_STALE_MS = 15_000

/** The room kinds currently offered for one on-module in this workspace. */
export function useModuleRoomKinds(workspaceId: string | null, moduleId: string, enabled: boolean) {
  return useQuery<readonly RoomKindOption[]>({
    queryKey: roomsQueryKeys.kinds(workspaceId ?? ''),
    queryFn: listRoomKinds,
    enabled: enabled && Boolean(workspaceId),
    staleTime: CREW_STALE_MS,
    retry: false,
    select: (kinds) => kinds.filter((kind) => kind.module === moduleId),
  })
}

/** Detailed crew configuration and suggestion comparison for one `<moduleId>/<kindName>`. */
export function useRoomKindCrew(
  workspaceId: string | null,
  moduleId: string,
  kindName: string,
  enabled: boolean,
) {
  return useQuery<RoomKindCrewDetail>({
    queryKey: roomsQueryKeys.crew(workspaceId ?? '', moduleId, kindName),
    queryFn: () => getRoomKindCrew(moduleId, kindName),
    enabled: enabled && Boolean(workspaceId) && Boolean(moduleId) && Boolean(kindName),
    staleTime: CREW_STALE_MS,
    retry: false,
  })
}

export interface SaveRoomKindCrewVars {
  readonly moduleId: string
  readonly kindName: string
  readonly body: UpdateRoomKindCrewInput
}

/** Save the workspace's crew for a room kind (D2/D4) and refresh kinds + crew caches. */
export function useUpdateRoomKindCrew(workspaceId: string | null) {
  const queryClient = useQueryClient()
  return useMutation<UpdateRoomKindCrewResult, unknown, SaveRoomKindCrewVars>({
    mutationFn: ({ moduleId, kindName, body }) => updateRoomKindCrew(moduleId, kindName, body),
    onSuccess: async (result, { moduleId, kindName }) => {
      queryClient.setQueryData(roomsQueryKeys.crew(workspaceId ?? '', moduleId, kindName), result)
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: roomsQueryKeys.kinds(workspaceId ?? '') }),
        queryClient.invalidateQueries({ queryKey: roomsQueryKeys.crew(workspaceId ?? '', moduleId, kindName) }),
        queryClient.invalidateQueries({ queryKey: ['agents'] }),
      ])
      toast.success(`Saved crew for ${result.label}.`)
    },
    onError: (error) => {
      toast.error(roomErrorMessage(error, 'The room crew could not be saved.'))
    },
  })
}

export interface ResetRoomKindCrewVars {
  readonly moduleId: string
  readonly kindName: string
}

/** Reset the workspace's crew for a room kind back to the module's suggestion. */
export function useResetRoomKindCrew(workspaceId: string | null) {
  const queryClient = useQueryClient()
  return useMutation<RoomKindCrewDetail, unknown, ResetRoomKindCrewVars>({
    mutationFn: ({ moduleId, kindName }) => resetRoomKindCrew(moduleId, kindName),
    onSuccess: async (result, { moduleId, kindName }) => {
      queryClient.setQueryData(roomsQueryKeys.crew(workspaceId ?? '', moduleId, kindName), result)
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: roomsQueryKeys.kinds(workspaceId ?? '') }),
        queryClient.invalidateQueries({ queryKey: roomsQueryKeys.crew(workspaceId ?? '', moduleId, kindName) }),
      ])
      toast.success(`Adopted the module's suggested crew for ${result.label}.`)
    },
    onError: (error) => {
      toast.error(roomErrorMessage(error, 'The room crew could not be reset.'))
    },
  })
}
