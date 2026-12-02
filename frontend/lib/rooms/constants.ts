/**
 * PRD-289 Wave 1 (US-108) — the Rooms page's names. The product name is still open (D13): the menu item, the page's
 * heading and its copy all read ROOMS_LABEL, so renaming the feature is this one line.
 */

/** The feature's name in the menu and on the page. */
export const ROOMS_LABEL = 'Rooms'

/** The page core owns (HOST_OWNED_ROUTES): no installed theme replaces it. */
export const ROOMS_HREF = '/rooms'

/** The query parameter naming the open room: `/rooms?room=<id>` (a search result links there). */
export const ROOM_PARAM = 'room'

/** The window event the board stream tells a room_changed frame as (lib/live/route-frame.ts). */
export const ROOM_CHANGED_EVENT = 'automatos:room-changed'

/** Shown for a message whose author has gone (the backend answers `author: null`). */
export const FORMER_MEMBER = 'Former member'

/** Shown, muted and with no author, for a message erased with its person (parts `[{type: "removed"}]`). */
export const REMOVED_MESSAGE = 'This message was removed'

/** The backend's room kinds in core (D3), with their labels. */
export const ROOM_KINDS = ['channel', 'standup'] as const
export type RoomKind = (typeof ROOM_KINDS)[number]
export const ROOM_KIND_LABELS: Readonly<Record<string, string>> = Object.freeze({
  channel: 'Channel',
  standup: 'Stand-up',
})

/** A member's room roles, as the backend names them; with their labels. */
export const ROOM_ROLES = ['owner', 'member', 'viewer'] as const
export type RoomRole = (typeof ROOM_ROLES)[number]
export const ROOM_ROLE_LABELS: Readonly<Record<string, string>> = Object.freeze({
  owner: 'Owner',
  member: 'Member',
  viewer: 'Viewer',
})

/** The longest room title the backend takes (orchestrator/api/rooms_models.py TITLE_MAX, chats.title). */
export const ROOM_TITLE_MAX = 255

/** The longest message the backend takes (rooms_models.py MESSAGE_TEXT_MAX). */
export const MESSAGE_TEXT_MAX = 20000
