/**
 * PRD-289 Wave 1 (US-108) — posting in a room. With no agent mentioned the answer is 201 JSON, the saved message; with
 * one, the chat's data stream: the person's message id in X-Room-Message-Id, and before each agent's frames a
 * `d:{"type":"room-turn","data":{agentId, agentName, replyTo}}` frame (format_aisdk_data's shape). The chat's own line
 * reader parses it; each room-turn opens a pending reply that the text frames fill, even when a frame is cut across
 * chunks. A refusal answers the backend's sentence; a request that never arrived, a failure; Stop's abort, aborted.
 * Only the network and apiClient are stubbed.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    getBaseUrl: () => 'https://api.automatos.test',
    getAuthHeaders: async () => ({ Authorization: 'Bearer t0k', 'X-Workspace-ID': 'w-1' }),
  },
}))

import { parseChatLine } from '@/lib/chat/turn-frames'
import { MESSAGE_ID_HEADER, REPLY_INTERRUPTED, SEND_FAILED, foldRoomFrame, postBody, postRoomMessage, type RoomTurn } from '../post-message'

const INPUT = { text: 'Ask @Auto and @Researcher', mentions: [{ type: 'agent' as const, id: 7 }, { type: 'agent' as const, id: 9 }] }

function turnFrame(agentId: number, agentName: string, replyTo: string): string {
  return `d:${JSON.stringify({ type: 'room-turn', data: { agentId, agentName, replyTo } })}\n`
}

function streamResponse(chunks: readonly string[], messageId: string | null = 'm-1'): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(new TextEncoder().encode(chunk))
      controller.close()
    },
  })
  const headers = new Headers({ 'content-type': 'text/plain; charset=utf-8', ...(messageId ? { [MESSAGE_ID_HEADER]: messageId } : {}) })
  return { ok: true, status: 200, headers, body } as unknown as Response
}

function jsonResponse(status: number, body: unknown): Response {
  return {
    ok: status < 400,
    status,
    headers: new Headers({ 'content-type': 'application/json' }),
    body: null,
    json: async () => body,
  } as unknown as Response
}

function handlers() {
  const snapshots: (readonly RoomTurn[])[] = []
  return { onPosted: vi.fn(), onTurns: vi.fn((turns: readonly RoomTurn[]) => void snapshots.push(turns)), snapshots }
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('parseChatLine reads the room-turn frame', () => {
  it('as the backend writes it', () => {
    expect(parseChatLine('d:{"type": "room-turn", "data": {"agentId": 7, "agentName": "Auto", "replyTo": "m-1"}}')).toEqual({
      kind: 'room-turn', agentId: 7, agentName: 'Auto', replyTo: 'm-1',
    })
  })

  it('without a reply-to or a name, and refuses one with no agent id', () => {
    expect(parseChatLine('d:{"type":"room-turn","data":{"agentId":7}}')).toEqual({ kind: 'room-turn', agentId: 7, agentName: '', replyTo: null })
    expect(parseChatLine('d:{"type":"room-turn","data":{"agentName":"Auto"}}')).toBeNull()
    expect(parseChatLine('d:{"type":"room-turn"}')).toBeNull()
  })
})

describe('foldRoomFrame', () => {
  it('attributes text to the latest turn, ignores text before any turn, keeps an error', () => {
    const start = { turns: [] as readonly RoomTurn[], error: null }
    const orphan = foldRoomFrame(start, { kind: 'text', text: 'stray' })
    expect(orphan.turns).toEqual([])
    const opened = foldRoomFrame(orphan, { kind: 'room-turn', agentId: 7, agentName: 'Auto', replyTo: 'm-1' })
    const filled = foldRoomFrame(foldRoomFrame(opened, { kind: 'text', text: 'Hi ' }), { kind: 'text', text: 'there' })
    expect(filled.turns).toEqual([{ agentId: 7, agentName: 'Auto', replyTo: 'm-1', text: 'Hi there' }])
    expect(foldRoomFrame(filled, { kind: 'error', message: 'It stopped.', code: null }).error).toBe('It stopped.')
  })

  it('takes narration out of the turn it was written in', () => {
    const opened = foldRoomFrame({ turns: [], error: null }, { kind: 'room-turn', agentId: 7, agentName: 'Auto', replyTo: null })
    const said = foldRoomFrame(opened, { kind: 'text', text: 'Checking. The answer.' })
    expect(foldRoomFrame(said, { kind: 'narration', text: 'Checking. ' }).turns[0].text).toBe('The answer.')
  })
})

describe('postRoomMessage', () => {
  it('posts text parts and the mentions to the room, with apiClient’s headers', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(201, { id: 'm-1' }))
    vi.stubGlobal('fetch', fetchMock)
    await postRoomMessage('room-1', INPUT, handlers(), new AbortController().signal)
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('https://api.automatos.test/api/rooms/room-1/messages')
    expect(init.method).toBe('POST')
    expect(init.headers).toMatchObject({ Authorization: 'Bearer t0k', 'X-Workspace-ID': 'w-1', 'Content-Type': 'application/json' })
    expect(JSON.parse(init.body)).toEqual(postBody(INPUT))
    expect(postBody(INPUT)).toEqual({
      parts: [{ type: 'text', text: 'Ask @Auto and @Researcher' }],
      mentions: [{ type: 'agent', id: 7 }, { type: 'agent', id: 9 }],
    })
    expect(postBody({ ...INPUT, replyTo: 'm-0' })).toMatchObject({ replyTo: 'm-0' })
  })

  it('answers the saved message on 201 JSON (no agent mentioned)', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(201, { id: 'm-1', parts: [] })))
    const outcome = await postRoomMessage('room-1', { text: 'hi', mentions: [] }, handlers(), new AbortController().signal)
    expect(outcome).toEqual({ kind: 'saved', message: { id: 'm-1', parts: [] } })
  })

  it('reads two agents’ replies, one after the other, from one stream cut mid-frame', async () => {
    const lines = `${turnFrame(7, 'Auto', 'm-1')}0:"Hello "\n0:"from Auto"\n${turnFrame(9, 'Researcher', 'm-1')}0:"Found it"\nd:{"type":"finish"}\n`
    const chunks = [lines.slice(0, 25), lines.slice(25, 60), lines.slice(60)]
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse(chunks)))
    const seen = handlers()
    const outcome = await postRoomMessage('room-1', INPUT, seen, new AbortController().signal)
    expect(outcome).toEqual({ kind: 'streamed', messageId: 'm-1', error: null })
    expect(seen.onPosted).toHaveBeenCalledWith('m-1')
    expect(seen.snapshots[seen.snapshots.length - 1]).toEqual([
      { agentId: 7, agentName: 'Auto', replyTo: 'm-1', text: 'Hello from Auto' },
      { agentId: 9, agentName: 'Researcher', replyTo: 'm-1', text: 'Found it' },
    ])
  })

  it('takes the saved id from the first room-turn when the header is not shown (across origins)', async () => {
    const lines = `${turnFrame(7, 'Auto', 'm-9')}0:"Hi"\n${turnFrame(9, 'Researcher', 'm-9')}0:"Yes"\n`
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse([lines], null)))
    const seen = handlers()
    const outcome = await postRoomMessage('room-1', INPUT, seen, new AbortController().signal)
    expect(outcome).toEqual({ kind: 'streamed', messageId: 'm-9', error: null })
    expect(seen.onPosted).toHaveBeenCalledTimes(1)
    expect(seen.onPosted).toHaveBeenCalledWith('m-9')
  })

  it('prefers the header to the room-turn, and tells it once', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse([`${turnFrame(7, 'Auto', 'other')}0:"Hi"\n`], 'm-1')))
    const seen = handlers()
    expect(await postRoomMessage('room-1', INPUT, seen, new AbortController().signal)).toMatchObject({ messageId: 'm-1' })
    expect(seen.onPosted).toHaveBeenCalledTimes(1)
    expect(seen.onPosted).toHaveBeenCalledWith('m-1')
  })

  it('is still a sent message with neither the header nor a room-turn', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse(['d:{"type":"finish"}\n'], null)))
    const seen = handlers()
    expect(await postRoomMessage('room-1', INPUT, seen, new AbortController().signal)).toEqual({ kind: 'streamed', messageId: null, error: null })
    expect(seen.onPosted).not.toHaveBeenCalled()
  })

  it('ends a stream that carried an error frame with its sentence', async () => {
    const lines = `${turnFrame(7, 'Auto', 'm-1')}e:{"message":"The model stopped answering.","code":"turn_failed"}\n`
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse([lines])))
    const outcome = await postRoomMessage('room-1', INPUT, handlers(), new AbortController().signal)
    expect(outcome).toEqual({ kind: 'streamed', messageId: 'm-1', error: 'The model stopped answering.' })
  })

  it('is still a sent message when the reply stream breaks off after the save', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    let sent = false
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent) {
          controller.error(new TypeError('network'))
          return
        }
        sent = true
        controller.enqueue(new TextEncoder().encode(`${turnFrame(7, 'Auto', 'm-1')}0:"Half"\n`))
      },
    })
    const headers = new Headers({ 'content-type': 'text/plain; charset=utf-8', [MESSAGE_ID_HEADER]: 'm-1' })
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, status: 200, headers, body } as unknown as Response))
    const seen = handlers()
    const outcome = await postRoomMessage('room-1', INPUT, seen, new AbortController().signal)
    expect(outcome).toEqual({ kind: 'streamed', messageId: 'm-1', error: REPLY_INTERRUPTED })
    expect(seen.onPosted).toHaveBeenCalledWith('m-1')
  })

  it('answers the backend’s own sentence on a refusal', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(422, { detail: 'Only a member of this room can be mentioned.' })))
    const outcome = await postRoomMessage('room-1', INPUT, handlers(), new AbortController().signal)
    expect(outcome).toEqual({ kind: 'refused', status: 422, message: 'Only a member of this room can be mentioned.' })
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(422, { detail: [{ msg: 'Value error, A message needs some text.' }] })))
    const validation = await postRoomMessage('room-1', INPUT, handlers(), new AbortController().signal)
    expect(validation).toMatchObject({ kind: 'refused', message: 'A message needs some text.' })
  })

  it('is a failure when the request never arrives, and aborted when Stop aborted it', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
    expect(await postRoomMessage('room-1', INPUT, handlers(), new AbortController().signal)).toEqual({ kind: 'failed', message: SEND_FAILED })
    const controller = new AbortController()
    controller.abort()
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new DOMException('aborted', 'AbortError')))
    expect(await postRoomMessage('room-1', INPUT, handlers(), controller.signal)).toEqual({ kind: 'aborted' })
  })
})
