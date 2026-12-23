/**
 * PRD-290 §5.6 (US-203) — what a described page's room and ticket buttons open, as the server decides it for this
 * viewer and the record the address names (`GET /api/modules/{id}/pages/{page_id}/opens?record=<id>`), through
 * apiClient. The browser never builds an address from the record itself: a button the answer leaves out is a room
 * or ticket this viewer may not open, and is not drawn.
 */
import { apiClient } from '@/lib/api-client'
import { roomHref } from '@/lib/rooms/links'
import { ticketHref } from '@/lib/ticket-links'

import { DOCUMENT_REFUSED } from './labels'
import { pathSegment, readAnswer } from './requests'
import type { PageOpen, PageOpens } from './types'

function isRecordLike(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** One button's answer: `{room: <id>}` or `{ticket: <id>}`; null otherwise. */
export function parsePageOpen(value: unknown): PageOpen | null {
  if (!isRecordLike(value) || Object.keys(value).length !== 1) return null
  if (typeof value.room === 'string' && value.room !== '') return { room: value.room }
  if (typeof value.ticket === 'number' && Number.isInteger(value.ticket) && value.ticket > 0) return { ticket: value.ticket }
  return null
}

/** `{opens: {<button id>: {room} | {ticket}}}` as a map; a button whose entry is off its shape is left out. */
export function parsePageOpens(value: unknown): PageOpens | null {
  if (!isRecordLike(value) || !isRecordLike(value.opens)) return null
  const entries = Object.entries(value.opens).flatMap(([id, item]) => {
    const parsed = parsePageOpen(item)
    return parsed === null ? [] : [[id, parsed] as const]
  })
  return Object.fromEntries(entries)
}

export function pageOpensPath(moduleId: string, pageId: string, recordId: string): string {
  const query = new URLSearchParams({ record: recordId }).toString()
  return `/api/modules/${pathSegment(moduleId)}/pages/${pathSegment(pageId)}/opens?${query}`
}

/** What the page's room and ticket buttons open for `recordId`, for this viewer. */
export async function getPageOpens(moduleId: string, pageId: string, recordId: string): Promise<PageOpens> {
  const answer = await apiClient.get<unknown>(pageOpensPath(moduleId, pageId, recordId))
  return readAnswer(answer, parsePageOpens, DOCUMENT_REFUSED)
}

/** Where a button's answer leads: the Rooms page at the room, or the board at the ticket. */
export function openHref(opened: PageOpen): string {
  return 'room' in opened ? roomHref(opened.room) : ticketHref(opened.ticket)
}
