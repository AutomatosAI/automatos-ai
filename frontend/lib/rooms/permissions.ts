/**
 * PRD-289 Wave 1 (US-108, §5.2, §5.10, D8, D10) — what the Rooms page offers a person, as far as the UI knows. The
 * server decides every one of these again; this only hides what it would refuse.
 *
 * The workspace role is the one GET /api/workspaces/current answers (the person's real per-tenant role; "owner" for the
 * local operator), read against the backend's role table (orchestrator/modules/policy/roles.py ROLE_PERMISSIONS):
 *   rooms:create   owner, admin, editor     make a room
 *   rooms:manage   owner, admin             rename, delete and change the members of ANY room of the workspace
 *   agents:execute owner, admin, editor     mention an agent (a viewer is never offered one)
 * The room role is the room read's `myRole`: an owner manages the room, an owner or member posts, a viewer reads.
 * An unknown workspace role grants nothing (fail closed, as the server's gate).
 *
 * The edition: `local` has one person (D10), so adding a person is never offered there; hosted and enterprise have many.
 */

const ROOM_CREATORS: readonly string[] = ['owner', 'admin', 'editor']
const ROOM_MANAGERS: readonly string[] = ['owner', 'admin']
const AGENT_RUNNERS: readonly string[] = ['owner', 'admin', 'editor']
const POSTING_ROOM_ROLES: readonly string[] = ['owner', 'member']
const ROOM_OWNER = 'owner'

function holds(role: string | null | undefined, roles: readonly string[]): boolean {
  return role != null && roles.includes(role)
}

/** Whether the person may make a room (`rooms:create`). */
export function mayCreateRooms(workspaceRole: string | null | undefined): boolean {
  return holds(workspaceRole, ROOM_CREATORS)
}

/** Whether the person may run agents (`agents:execute`), and so be offered one to mention or add. */
export function mayRunAgents(workspaceRole: string | null | undefined): boolean {
  return holds(workspaceRole, AGENT_RUNNERS)
}

export interface RoomAccessInput {
  readonly workspaceRole: string | null | undefined
  /** The room read's `myRole`; null for a manager who is not a member. */
  readonly myRole: string | null | undefined
  /** True on an edition with one person (`local`). */
  readonly onePerson: boolean
}

export interface RoomAbilities {
  /** The composer shows. */
  readonly canPost: boolean
  /** Agents are offered when `@` is typed. */
  readonly canMentionAgents: boolean
  /** Rename, delete, add and remove members. */
  readonly canManage: boolean
  readonly canAddPeople: boolean
  readonly canAddAgents: boolean
  /** Leave is offered to a member. */
  readonly canLeave: boolean
}

/** What one room offers this person. */
export function roomAbilities({ workspaceRole, myRole, onePerson }: RoomAccessInput): RoomAbilities {
  const canPost = holds(myRole, POSTING_ROOM_ROLES)
  const canManage = myRole === ROOM_OWNER || holds(workspaceRole, ROOM_MANAGERS)
  return {
    canPost,
    canMentionAgents: canPost && mayRunAgents(workspaceRole),
    canManage,
    canAddPeople: canManage && !onePerson,
    canAddAgents: canManage,
    canLeave: myRole != null,
  }
}
