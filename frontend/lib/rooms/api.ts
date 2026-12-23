/**
 * PRD-289 Wave 1 (US-108) — the room routes (orchestrator/api/rooms.py, rooms_members.py), through apiClient only.
 * Posting a message is lib/rooms/post-message.ts: its answer may be the chat's data stream, which apiClient.request
 * cannot hand over. A refusal throws apiClient's error, whose body carries the backend's sentence (lib/rooms/errors.ts).
 */
import { apiClient } from '@/lib/api-client'
import type {
  AgentAsksPage,
  CreateRoomInput,
  CreatedRoom,
  MemberType,
  NewRoomMember,
  OpenTicketRoomInput,
  OpenedTicketRoom,
  Room,
  RoomKindCrewDetail,
  RoomKindOption,
  RoomMessagePart,
  RoomMessagesPage,
  RoomSearchResult,
  RoomSummary,
  UpdateRoomKindCrewInput,
  UpdateRoomKindCrewResult,
} from './types'

export const ROOMS_PATH = '/api/rooms'

export function roomPath(roomId: string): string {
  return `${ROOMS_PATH}/${encodeURIComponent(roomId)}`
}

export function roomMessagesPath(roomId: string): string {
  return `${roomPath(roomId)}/messages`
}

export function roomReadPath(roomId: string): string {
  return `${roomPath(roomId)}/read`
}

/** The person's rooms, most recent activity first. */
export async function listRooms(): Promise<readonly RoomSummary[]> {
  const answer = await apiClient.get<{ rooms: RoomSummary[] }>(ROOMS_PATH)
  return answer?.rooms ?? []
}

/**
 * PRD-291 (§4.3) — the person's rooms that one agent is an active member of (`GET /api/rooms?agent_id=`), most recent
 * activity first, each as `listRooms` answers it; never a room the person is not in. For the agent page's General tab.
 * A function of its own, not a parameter of `listRooms`: that one is a react-query `queryFn` (hooks/use-rooms.ts), which
 * is handed the query's context as its first argument.
 */
export async function listAgentRooms(agentId: number): Promise<readonly RoomSummary[]> {
  const answer = await apiClient.get<{ rooms: RoomSummary[] }>(`${ROOMS_PATH}?agent_id=${encodeURIComponent(String(agentId))}`)
  return answer?.rooms ?? []
}

export function getRoom(roomId: string): Promise<Room> {
  return apiClient.get<Room>(roomPath(roomId))
}

/** A page of messages, oldest first: the newest without `before`, else those older than the message it names. */
export function getRoomMessages(roomId: string, before: string | null = null): Promise<RoomMessagesPage> {
  const query = before ? `?before=${encodeURIComponent(before)}` : ''
  return apiClient.get<RoomMessagesPage>(`${roomMessagesPath(roomId)}${query}`)
}

export function createRoom(input: CreateRoomInput): Promise<CreatedRoom> {
  const body: Record<string, unknown> = {
    title: input.title,
    roomKind: input.roomKind,
    members: input.members,
  }
  if (input.agentIds !== undefined) body.agentIds = input.agentIds
  if (input.includeAuto !== undefined) body.includeAuto = input.includeAuto
  return apiClient.post<CreatedRoom>(ROOMS_PATH, body)
}

/** PRD-297 Wave 5 (US-501) — path to open a room from a board ticket. */
export function ticketRoomPath(taskId: string | number): string {
  return `/api/v1/tasks/${encodeURIComponent(String(taskId))}/room`
}

/** PRD-297 Wave 5 (US-501) — open a room of a chosen kind from a board ticket. */
export function openRoomFromTicket(taskId: string | number, input: OpenTicketRoomInput): Promise<OpenedTicketRoom> {
  const body: Record<string, unknown> = { roomKind: input.roomKind }
  if (input.title !== undefined && input.title.trim()) body.title = input.title.trim()
  if (input.agentIds !== undefined) body.agentIds = input.agentIds
  if (input.includeAuto !== undefined) body.includeAuto = input.includeAuto
  return apiClient.post<OpenedTicketRoom>(ticketRoomPath(taskId), body)
}

/** PRD-290 §5.4 / PRD-297 §5.6 — the kinds a room can be made of here: core's, then those of the modules on in the workspace. */
export async function listRoomKinds(): Promise<readonly RoomKindOption[]> {
  const answer = await apiClient.get<{ kinds: RoomKindOption[] }>(`${ROOMS_PATH}/kinds`)
  return answer?.kinds ?? []
}

/** PRD-297 §5.6 — path for reading, saving, or resetting a room kind's workspace crew. */
export function roomKindCrewPath(moduleId: string, kindName: string): string {
  return `${ROOMS_PATH}/kinds/${encodeURIComponent(moduleId)}/${encodeURIComponent(kindName)}/crew`
}

/** PRD-297 US-301 — read the workspace's crew and module suggestion for one room kind. */
export function getRoomKindCrew(moduleId: string, kindName: string): Promise<RoomKindCrewDetail> {
  return apiClient.get<RoomKindCrewDetail>(roomKindCrewPath(moduleId, kindName))
}

/** PRD-297 US-301 (D2/D4) — save the workspace's crew for one room kind (grants module access in the same step). */
export function updateRoomKindCrew(
  moduleId: string,
  kindName: string,
  input: UpdateRoomKindCrewInput,
): Promise<UpdateRoomKindCrewResult> {
  return apiClient.put<UpdateRoomKindCrewResult>(roomKindCrewPath(moduleId, kindName), input)
}

/** PRD-297 US-301 — reset the workspace's crew for one room kind back to the module's suggestion. */
export function resetRoomKindCrew(moduleId: string, kindName: string): Promise<RoomKindCrewDetail> {
  return apiClient.delete<RoomKindCrewDetail>(roomKindCrewPath(moduleId, kindName))
}

export function renameRoom(roomId: string, title: string): Promise<Room> {
  return apiClient.patch<Room>(roomPath(roomId), { title })
}

export function deleteRoom(roomId: string): Promise<{ deleted: boolean; id: string }> {
  return apiClient.delete<{ deleted: boolean; id: string }>(roomPath(roomId))
}

/** Add a person (in a room role) or an agent; the room as it is now. */
export function addRoomMember(roomId: string, member: NewRoomMember): Promise<Room> {
  const body = member.role ? { type: member.type, id: member.id, role: member.role } : { type: member.type, id: member.id }
  return apiClient.post<Room>(`${roomPath(roomId)}/members`, body)
}

export function removeRoomMember(roomId: string, type: MemberType, memberId: number): Promise<Room> {
  const query = `type=${encodeURIComponent(type)}&id=${encodeURIComponent(String(memberId))}`
  return apiClient.delete<Room>(`${roomPath(roomId)}/members?${query}`)
}

export function leaveRoom(roomId: string): Promise<{ left: boolean; newOwnerUserId: number | null }> {
  return apiClient.post<{ left: boolean; newOwnerUserId: number | null }>(`${roomPath(roomId)}/leave`)
}

/** PRD-289 Wave 4 (D12): mute the room for this person only, so a mention of them sends no push; idempotent. */
export function muteRoom(roomId: string): Promise<{ muted: boolean }> {
  return apiClient.post<{ muted: boolean }>(`${roomPath(roomId)}/mute`)
}

/** Unmute the room for this person; idempotent. */
export function unmuteRoom(roomId: string): Promise<{ muted: boolean }> {
  return apiClient.delete<{ muted: boolean }>(`${roomPath(roomId)}/mute`)
}

/** Issue #1806: advance the caller's read watermark for this room (`POST /api/rooms/{id}/read`). */
export function markRoomRead(roomId: string): Promise<{ roomId: string; lastReadAt: string | null }> {
  return apiClient.post<{ roomId: string; lastReadAt: string | null }>(roomReadPath(roomId))
}

/** Messages holding the words, newest first, over the person's rooms only. */
export async function searchRooms(words: string): Promise<readonly RoomSearchResult[]> {
  const answer = await apiClient.get<{ results: RoomSearchResult[] }>(`${ROOMS_PATH}/search?q=${encodeURIComponent(words)}`)
  return answer?.results ?? []
}

export const AGENT_ASKS_PATH = `${ROOMS_PATH}/asks`

/**
 * PRD-289 Wave 2 (D14) — one agent's asks, sent and received, from the rooms the person is a member of only; with
 * `before`, the page older than that cursor (`nextBefore`). For the agent page; the Rooms page does not read it.
 */
export function listAgentAsks(agentId: number, before: string | null = null): Promise<AgentAsksPage> {
  const query = `agent_id=${encodeURIComponent(String(agentId))}${before ? `&before=${encodeURIComponent(before)}` : ''}`
  return apiClient.get<AgentAsksPage>(`${AGENT_ASKS_PATH}?${query}`)
}

export const AGENT_REPLIES_PATH = `${ROOMS_PATH}/replies`

/** One of an agent's replies in a room, as `GET /api/rooms/replies?agent_id=` lists it (PRD-291 US-307). */
export interface AgentReply {
  readonly id: string
  readonly room: { readonly id: string; readonly title: string }
  readonly createdAt: string | null
  /** The start of the reply's text, as the room previews it. */
  readonly excerpt: string
  /** Sanitized message parts (text, reasoning, narration, receipts) for inline expansion. */
  readonly parts?: readonly RoomMessagePart[]
}

/** One page of an agent's replies; `nextBefore` pages further back while `hasMore`. */
export interface AgentRepliesPage {
  readonly replies: readonly AgentReply[]
  readonly hasMore: boolean
  readonly nextBefore: string | null
}

/**
 * PRD-291 US-307 (PRD-289 D15) — one agent's replies, newest first, from the rooms the person is a member of only; with
 * `before`, the page older than that cursor (`nextBefore`). For the agent page. A body without `replies` is an empty
 * last page.
 */
export async function listAgentReplies(agentId: number, before: string | null = null): Promise<AgentRepliesPage> {
  const query = `agent_id=${encodeURIComponent(String(agentId))}${before ? `&before=${encodeURIComponent(before)}` : ''}`
  const answer = await apiClient.get<Partial<AgentRepliesPage> | undefined>(`${AGENT_REPLIES_PATH}?${query}`)
  return {
    replies: answer?.replies ?? [],
    hasMore: answer?.hasMore === true,
    nextBefore: answer?.nextBefore ?? null,
  }
}

/** Stop the replies to one saved message of the person's own (the turns lane's route; the answer is chat's cancel's). */
export function cancelRoomTurn(roomId: string, messageId: string): Promise<{ cancelled: boolean }> {
  return apiClient.post<{ cancelled: boolean }>(`${roomPath(roomId)}/cancel`, { messageId })
}
