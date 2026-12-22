/**
 * PRD-315 2.8 — where the org chart opens: the whole chart while its cards can still be read at that size, and
 * otherwise the top of the chart at a size they can be read at, centred on the agent most of the others report to.
 */
import type { Edge, Node, Viewport } from 'reactflow'

/** A card's size on the chart, in the chart's own units. */
export const NODE_WIDTH = 220
export const NODE_HEIGHT = 120

/** The smallest size a card is still readable at; a chart that only fits below it opens on its top instead. */
export const READABLE_ZOOM = 0.85
/** A small chart opens at its cards' own size, never larger. */
const FULL_SIZE = 1
/** The space left around the chart, in screen pixels. */
const MARGIN = 32

export interface Frame {
  readonly width: number
  readonly height: number
}

/** The top card with the most lines out of it (the first of them when several tie). */
function topCard(nodes: readonly Node[], edges: readonly Pick<Edge, 'source'>[], top: number): Node {
  const reports = (node: Node) => edges.filter((edge) => edge.source === node.id).length
  return nodes
    .filter((node) => node.position.y === top)
    .reduce((best, node) => (reports(node) > reports(best) ? node : best))
}

export function openingViewport(
  nodes: readonly Node[],
  edges: readonly Pick<Edge, 'source'>[],
  frame: Frame,
): Viewport {
  if (nodes.length === 0) return { x: 0, y: 0, zoom: FULL_SIZE }
  const left = Math.min(...nodes.map((node) => node.position.x))
  const right = Math.max(...nodes.map((node) => node.position.x + NODE_WIDTH))
  const top = Math.min(...nodes.map((node) => node.position.y))
  const bottom = Math.max(...nodes.map((node) => node.position.y + NODE_HEIGHT))
  const whole = Math.min(
    (frame.width - 2 * MARGIN) / (right - left),
    (frame.height - 2 * MARGIN) / (bottom - top),
    FULL_SIZE,
  )
  const fits = whole >= READABLE_ZOOM
  const zoom = fits ? whole : READABLE_ZOOM
  const centre = fits ? (left + right) / 2 : topCard(nodes, edges, top).position.x + NODE_WIDTH / 2
  return { x: frame.width / 2 - centre * zoom, y: MARGIN - top * zoom, zoom }
}
