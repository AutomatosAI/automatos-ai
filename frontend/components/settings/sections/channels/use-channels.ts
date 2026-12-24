'use client'

/**
 * PRD-293 US-112, US-407: the data behind Settings → Channels.
 *
 * - `useChannelPlatforms`: the server's one list of connectable platforms (`GET /api/channels/platforms`).
 * - `useConnectedChannels`: the workspace's stored channels (`GET /api/channels`), including any
 *   whose platform is no longer served.
 * - `useChannelActions`: connect, remove, start and test; each refreshes the stored channels.
 *
 * A read that fails, or answers something other than a list, is an error, never an empty list.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiClient, type ApiHttpError } from '@/lib/api-client'
import { useWorkspace } from '@/hooks/use-workspace'
import {
  CHANNEL_PLATFORMS_PATH,
  CHANNELS_PATH,
  type ChannelPlatform,
  type ChannelVerify,
  type ConnectChannelAnswer,
  type ConnectChannelRequest,
  type ConnectedChannel,
  type RemovedChannel,
} from '@/components/settings/channels/channel-types'

const CHANNEL_PLATFORMS_KEY = ['channel-platforms'] as const
const CONNECTED_CHANNELS_ROOT = ['connected-channels'] as const

/** The stored channels are per workspace, so their cache key carries the workspace id. */
const connectedChannelsKey = (workspaceId: string | null) =>
  [...CONNECTED_CHANNELS_ROOT, workspaceId] as const

async function readList<T>(path: string): Promise<T[]> {
  const answer = await apiClient.get<unknown>(path)
  if (!Array.isArray(answer)) throw new Error(`Unexpected answer from ${path}`)
  return answer as T[]
}

const channelPath = (channelId: string) => `${CHANNELS_PATH}/${encodeURIComponent(channelId)}`

export function useChannelPlatforms() {
  return useQuery<ChannelPlatform[], ApiHttpError>({
    queryKey: CHANNEL_PLATFORMS_KEY,
    queryFn: () => readList<ChannelPlatform>(CHANNEL_PLATFORMS_PATH),
    retry: false,
  })
}

export function useConnectedChannels() {
  const { workspaceId } = useWorkspace()
  return useQuery<ConnectedChannel[], ApiHttpError>({
    queryKey: connectedChannelsKey(workspaceId),
    queryFn: () => readList<ConnectedChannel>(CHANNELS_PATH),
    retry: false,
  })
}

export function useChannelActions() {
  const queryClient = useQueryClient()
  const refresh = () => queryClient.invalidateQueries({ queryKey: CONNECTED_CHANNELS_ROOT })

  const connect = useMutation<ConnectChannelAnswer, ApiHttpError, ConnectChannelRequest>({
    mutationFn: (request) => apiClient.post<ConnectChannelAnswer>(CHANNELS_PATH, request),
    onSuccess: refresh,
  })
  const remove = useMutation<RemovedChannel | undefined, ApiHttpError, string>({
    mutationFn: (channelId) => apiClient.delete<RemovedChannel | undefined>(channelPath(channelId)),
    onSettled: refresh,
  })
  const start = useMutation<unknown, ApiHttpError, string>({
    mutationFn: (channelId) => apiClient.post(`${channelPath(channelId)}/start`),
    onSuccess: refresh,
  })
  const test = useMutation<ChannelVerify, ApiHttpError, string>({
    mutationFn: (channelId) => apiClient.post<ChannelVerify>(`${channelPath(channelId)}/test`),
    onSuccess: refresh,
  })
  return { connect, remove, start, test }
}

export type ChannelActions = ReturnType<typeof useChannelActions>
