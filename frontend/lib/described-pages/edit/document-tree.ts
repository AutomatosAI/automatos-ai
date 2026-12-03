/**
 * PRD-288 Wave 3 (§11.4) — the shape of a page document, changed without changing the one given:
 * the order of the parts, removing one (a container takes its children with it), adding one under
 * `root`. Every function returns a new document; a refusal is a sentence, never a thrown error.
 */
import type { PageComponent, PageDocument, TileSpec } from '../types'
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
  CANNOT_REMOVE_ROOT,
  COMPONENT_NAMES,
  NEW_HEADING_TEXT,
  NEW_TEXT_TEXT,
  NOT_ON_PAGE,
  NO_PLACE_TO_ADD,
  TOO_MANY_COMPONENTS,
  tooFewParts,
} from './labels'

export type Container = Extract<PageComponent, { readonly children: readonly string[] }>
export type EditResult =
  | { readonly ok: true; readonly document: PageDocument }
  | { readonly ok: false; readonly reason: string }

export type NewComponent =
  | { readonly kind: 'Tiles'; readonly type: string; readonly label: string }
  | { readonly kind: 'RecordList'; readonly type: string; readonly titleField: string }
  | { readonly kind: 'Text' }
  | { readonly kind: 'Heading' }

export interface OutlineRow {
  readonly component: PageComponent
  readonly depth: number
  readonly canMoveUp: boolean
  readonly canMoveDown: boolean
  readonly canRemove: boolean
}

const ID_PATTERN = /^[a-z][a-z0-9-]{0,31}$/
const ID_FALLBACK_BASE = 'part'
/** Room kept for the "-NN" suffix that makes an id new. */
const ID_SUFFIX_ROOM = 4

export function isContainer(component: PageComponent): component is Container {
  return component.component === 'Stack' || component.component === 'Columns'
}

/** The fewest and most children a container may have (§11.4). */
export function childLimits(container: Container): { readonly min: number; readonly max: number } {
  return container.component === 'Stack'
    ? { min: MIN_STACK_CHILDREN, max: MAX_STACK_CHILDREN }
    : { min: MIN_COLUMNS_CHILDREN, max: MAX_COLUMNS_CHILDREN }
}

export function findComponent(doc: PageDocument, id: string): PageComponent | undefined {
  return doc.components.find((component) => component.id === id)
}

export function parentOf(doc: PageDocument, id: string): Container | undefined {
  return doc.components.filter(isContainer).find((container) => container.children.includes(id))
}

function withChildren(doc: PageDocument, containerId: string, children: readonly string[]): PageDocument {
  return {
    ...doc,
    components: doc.components.map((component) =>
      component.id === containerId && isContainer(component) ? { ...component, children } : component,
    ),
  }
}

/** The page's parts depth first from `root`, with what each may do. Anything unreachable is left out. */
export function outline(doc: PageDocument): readonly OutlineRow[] {
  const rows: OutlineRow[] = []
  const seen = new Set<string>()
  const visit = (id: string, depth: number, siblings: readonly string[]) => {
    const component = findComponent(doc, id)
    if (!component || seen.has(id)) return
    seen.add(id)
    const at = siblings.indexOf(id)
    rows.push({
      component,
      depth,
      canMoveUp: at > 0,
      canMoveDown: at >= 0 && at < siblings.length - 1,
      canRemove: id !== ROOT_ID,
    })
    if (isContainer(component)) component.children.forEach((child) => visit(child, depth + 1, component.children))
  }
  visit(ROOT_ID, 0, [])
  return rows
}

/** Every id below `id`, `id` included. */
function subtreeIds(doc: PageDocument, id: string): ReadonlySet<string> {
  const ids = new Set<string>()
  const walk = (current: string) => {
    if (ids.has(current)) return
    ids.add(current)
    const component = findComponent(doc, current)
    if (component && isContainer(component)) component.children.forEach(walk)
  }
  walk(id)
  return ids
}

/** Moves a part one place up or down among its siblings; the same document when it cannot move. */
export function moveChild(doc: PageDocument, id: string, direction: 'up' | 'down'): PageDocument {
  const parent = parentOf(doc, id)
  if (!parent) return doc
  const from = parent.children.indexOf(id)
  const to = direction === 'up' ? from - 1 : from + 1
  if (to < 0 || to >= parent.children.length) return doc
  const children = [...parent.children]
  children[from] = parent.children[to]
  children[to] = id
  return withChildren(doc, parent.id, children)
}

/** Removes a part, and a container's children with it; `root` and a part a container needs stay. */
export function removeComponent(doc: PageDocument, id: string): EditResult {
  if (id === ROOT_ID) return { ok: false, reason: CANNOT_REMOVE_ROOT }
  const parent = parentOf(doc, id)
  if (!parent) return { ok: false, reason: NOT_ON_PAGE }
  const { min } = childLimits(parent)
  if (parent.children.length - 1 < min) {
    return { ok: false, reason: tooFewParts(COMPONENT_NAMES[parent.component], min) }
  }
  const gone = subtreeIds(doc, id)
  const kept = doc.components
    .filter((component) => !gone.has(component.id))
    .map((component) =>
      component.id === parent.id && isContainer(component)
        ? { ...component, children: component.children.filter((child) => child !== id) }
        : component,
    )
  return { ok: true, document: { ...doc, components: kept } }
}

function idBase(text: string): string {
  const slug = text.toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+/, '')
  const base = /^[a-z]/.test(slug) ? slug : `${ID_FALLBACK_BASE}-${slug}`
  return base.slice(0, MAX_ID_LENGTH - ID_SUFFIX_ROOM).replace(/-+$/, '') || ID_FALLBACK_BASE
}

/** An id that fits the grammar and is not yet in the document: `base`, then `base-2`, `base-3`, … */
export function newComponentId(doc: PageDocument, base: string): string {
  const taken = new Set(doc.components.map((component) => component.id))
  const stem = idBase(base)
  let candidate = stem
  for (let n = 2; taken.has(candidate) || !ID_PATTERN.test(candidate); n += 1) candidate = `${stem}-${n}`
  return candidate
}

function build(doc: PageDocument, spec: NewComponent): PageComponent {
  switch (spec.kind) {
    case 'Tiles': {
      const tile: TileSpec = { label: spec.label, type: spec.type }
      return { id: newComponentId(doc, `tiles-${spec.type}`), component: 'Tiles', tiles: [tile] }
    }
    case 'RecordList':
      return {
        id: newComponentId(doc, `list-${spec.type}`),
        component: 'RecordList',
        type: spec.type,
        columns: [spec.titleField],
      }
    case 'Heading':
      return { id: newComponentId(doc, 'heading'), component: 'Heading', text: NEW_HEADING_TEXT }
    default:
      return { id: newComponentId(doc, 'text'), component: 'Text', text: NEW_TEXT_TEXT }
  }
}

/** Why nothing more can go under `root`, or null when there is room. */
export function addRefusal(doc: PageDocument): string | null {
  if (doc.components.length >= MAX_COMPONENTS) return TOO_MANY_COMPONENTS
  const root = findComponent(doc, ROOT_ID)
  if (!root || !isContainer(root) || root.children.length >= childLimits(root).max) return NO_PLACE_TO_ADD
  return null
}

/** Adds a new part at the end of `root`'s children. */
export function addComponent(doc: PageDocument, spec: NewComponent): EditResult {
  const refusal = addRefusal(doc)
  if (refusal) return { ok: false, reason: refusal }
  const component = build(doc, spec)
  const root = findComponent(doc, ROOT_ID) as Container
  const next = withChildren(doc, ROOT_ID, [...root.children, component.id])
  return { ok: true, document: { ...next, components: [...next.components, component] } }
}
