/**
 * PRD-288 Wave 3 (§11.4) on PRD-300's message (US-221): the shape of a module's page, changed without changing the
 * message given: the parts in order with what each may do, moving one, removing one (a container takes its children
 * with it), adding one at the end of `root`. Moving and removing are the dashboards' own edits
 * (lib/dashboards/edit.ts) with this page's sentences; adding is the module page's, because it adds record
 * components a dashboard never holds. Every edit answers `{message, refused}`; a refusal is a sentence.
 */
import { childrenOf, componentOf, isContainer } from '@/lib/dashboards/document'
import { moveDown, moveUp, removePart, type Edited, type PartWords } from '@/lib/dashboards/edit'
import type { PageComponent as MessagePart, PageMessage } from '@/lib/dashboards/types'

import type { TileSpec } from '../types'
import {
  MAX_COLUMNS_CHILDREN,
  MAX_COMPONENTS,
  MAX_ID_LENGTH,
  MAX_STACK_CHILDREN,
  MIN_COLUMNS_CHILDREN,
  MIN_STACK_CHILDREN,
  ROOT_ID,
} from './caps'
import {
  CANNOT_MOVE_ROOT,
  CANNOT_REMOVE_ROOT,
  COMPONENT_NAMES,
  NEW_HEADING_TEXT,
  NEW_TEXT_TEXT,
  NOT_ON_PAGE,
  NO_PLACE_TO_ADD,
  TOO_MANY_COMPONENTS,
  tooFewParts,
} from './labels'

export type NewComponent =
  | { readonly kind: 'Tiles'; readonly type: string; readonly label: string }
  | { readonly kind: 'RecordList'; readonly type: string; readonly titleField: string }
  | { readonly kind: 'Text' }
  | { readonly kind: 'Heading' }

export interface OutlineRow {
  readonly component: MessagePart
  readonly depth: number
  readonly canMoveUp: boolean
  readonly canMoveDown: boolean
  readonly canRemove: boolean
}

/** A module page's sentences for the dashboards' moves and removal. */
export const MODULE_PART_WORDS: PartWords = Object.freeze({
  notOnPage: NOT_ON_PAGE,
  cannotMoveTop: CANNOT_MOVE_ROOT,
  cannotRemoveTop: CANNOT_REMOVE_ROOT,
  rowKeepsTwo: tooFewParts(COMPONENT_NAMES.Columns, MIN_COLUMNS_CHILDREN),
  topKeepsOne: tooFewParts(COMPONENT_NAMES.Stack, MIN_STACK_CHILDREN),
  sectionKeepsOne: tooFewParts(COMPONENT_NAMES.Section, MIN_STACK_CHILDREN),
})

/** A component's id: a lower-case letter, then up to 31 lower-case letters, digits or underscores (no hyphen). */
const ID_PATTERN = /^[a-z][a-z0-9_]{0,31}$/
const ID_FALLBACK_BASE = 'part'
const ID_SEPARATOR = '_'
/** Room kept for the "_NN" suffix that makes an id new. */
const ID_SUFFIX_ROOM = 4

/** The most children a container holds (§5.2). */
function childMax(container: MessagePart): number {
  return container.component === 'Stack' ? MAX_STACK_CHILDREN : MAX_COLUMNS_CHILDREN
}

/** The page's parts depth first from `root`, with what each may do. Anything unreachable is left out. */
export function outline(message: PageMessage): readonly OutlineRow[] {
  const seen = new Set<string>()
  const visit = (id: string, depth: number, siblings: readonly string[]): readonly OutlineRow[] => {
    const component = componentOf(message, id)
    if (component === undefined || seen.has(id)) return []
    seen.add(id)
    const at = siblings.indexOf(id)
    const row: OutlineRow = {
      component,
      depth,
      canMoveUp: at > 0,
      canMoveDown: at >= 0 && at < siblings.length - 1,
      canRemove: id !== ROOT_ID,
    }
    const children = childrenOf(component)
    return [row, ...children.flatMap((child) => visit(child, depth + 1, children))]
  }
  return visit(ROOT_ID, 0, [])
}

/** Moves a part one place up or down among its siblings. */
export function movePart(message: PageMessage, id: string, direction: 'up' | 'down'): Edited {
  return direction === 'up' ? moveUp(message, id, MODULE_PART_WORDS) : moveDown(message, id, MODULE_PART_WORDS)
}

/** Removes a part, and a container's children with it; `root` and a part a container needs stay. */
export function removeModulePart(message: PageMessage, id: string): Edited {
  return removePart(message, id, MODULE_PART_WORDS)
}

function idBase(text: string): string {
  const slug = text.toLowerCase().replace(/[^a-z0-9_]+/g, ID_SEPARATOR).replace(/^_+/, '')
  const base = /^[a-z]/.test(slug) ? slug : `${ID_FALLBACK_BASE}${ID_SEPARATOR}${slug}`
  return base.slice(0, MAX_ID_LENGTH - ID_SUFFIX_ROOM).replace(/_+$/, '') || ID_FALLBACK_BASE
}

/** An id that fits the grammar and is not yet on the page: `base`, then `base_2`, `base_3`, … */
export function newComponentId(message: PageMessage, base: string): string {
  const taken = new Set(message.createSurface.components.map((component) => component.id))
  const stem = idBase(base)
  const candidates = Array.from({ length: MAX_COMPONENTS + 1 }, (_, index) => (index === 0 ? stem : `${stem}${ID_SEPARATOR}${index + 1}`))
  return candidates.find((candidate) => !taken.has(candidate) && ID_PATTERN.test(candidate)) ?? stem
}

function build(message: PageMessage, spec: NewComponent): MessagePart {
  switch (spec.kind) {
    case 'Tiles': {
      const tile: TileSpec = { label: spec.label, type: spec.type }
      return { id: newComponentId(message, `tiles_${spec.type}`), component: 'Tiles', tiles: [tile] }
    }
    case 'RecordList':
      return { id: newComponentId(message, `list_${spec.type}`), component: 'RecordList', type: spec.type, columns: [spec.titleField] }
    case 'Heading':
      return { id: newComponentId(message, 'heading'), component: 'Heading', text: NEW_HEADING_TEXT }
    case 'Text':
      return { id: newComponentId(message, 'text'), component: 'Text', text: NEW_TEXT_TEXT }
  }
}

/** Why nothing more can go under `root`, or null when there is room. */
export function addRefusal(message: PageMessage): string | null {
  if (message.createSurface.components.length >= MAX_COMPONENTS) return TOO_MANY_COMPONENTS
  const root = componentOf(message, ROOT_ID)
  if (root === undefined || !isContainer(root) || childrenOf(root).length >= childMax(root)) return NO_PLACE_TO_ADD
  return null
}

/** Adds a new part at the end of `root`'s children. */
export function addPart(message: PageMessage, spec: NewComponent): Edited {
  const refused = addRefusal(message)
  if (refused !== null) return { message, refused }
  const part = build(message, spec)
  const components = message.createSurface.components.map((component) =>
    component.id === ROOT_ID ? { ...component, children: [...childrenOf(component), part.id] } : component,
  )
  return { message: { ...message, createSurface: { ...message.createSurface, components: [...components, part] } }, refused: null }
}
