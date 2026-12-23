/**
 * PRD-315 5.7 — a tool call reads as plain words in every state (lib/chat/tool-words.ts): the words written for it,
 * else its name's own verb and thing, and never a raw name with underscores.
 */
import { describe, expect, it } from 'vitest'

import { sourceWords, toolOwnName, toolWords } from '../tool-words'

const done = (toolName: string, input?: unknown) => toolWords({ toolName, input, state: 'completed' })

describe('toolWords', () => {
  it('says what a tool did, in the words written for it', () => {
    expect(done('platform_create_task')).toBe('Created a ticket')
    expect(done('search_knowledge')).toBe('Searched your documents')
    expect(done('search_codebase')).toBe('Searched your code')
    expect(done('smart_query_database')).toBe('Looked in your database')
    expect(done('workspace_exec')).toBe('Ran a command')
  })

  it('says it by the state of the call', () => {
    const call = { toolName: 'platform_create_task' }
    expect(toolWords({ ...call, state: 'running' })).toBe('Creating a ticket')
    expect(toolWords({ ...call, state: 'completed' })).toBe('Created a ticket')
    expect(toolWords({ ...call, state: 'error' })).toBe('Could not create a ticket')
    // an ask that waits for the owner, and a call that never ran, have not done it
    expect(toolWords({ ...call, state: 'error', waiting: true })).toBe('Create a ticket')
    expect(toolWords({ ...call, state: 'completed', skipped: true })).toBe('Create a ticket')
  })

  it('reads the action a wrapper carries, and says so plainly when it carries none', () => {
    expect(done('platform_execute', { action: 'platform_create_mission' })).toBe('Created a Mission')
    expect(done('platform_execute', {})).toBe('Used an Automatos tool')
    expect(done('composio_execute', {})).toBe('Used a connected app')
    expect(done('composio_execute')).toBe('Used a connected app')
  })

  it("names the connected app first, then what was done in it", () => {
    expect(done('composio_execute', { action: 'GMAIL_SEND_EMAIL' })).toBe('Gmail: sent the email')
    expect(done('GOOGLECALENDAR_CREATE_EVENT')).toBe('Google Calendar: created the event')
    expect(done('ONE_DRIVE_LIST_FILES')).toBe('OneDrive: listed the files')
    expect(done('composio_execute', { app: 'SLACK' })).toBe('Used Slack')
    expect(done('TWITTER_CREATION_OF_A_POST')).toBe('Used Twitter: creation of a post')
    expect(toolWords({ toolName: 'composio_execute', input: { action: 'GMAIL_SEND_EMAIL' }, state: 'error' }))
      .toBe('Gmail: could not send the email')
  })

  it("reads a tool nobody wrote words for out of its own name", () => {
    expect(done('platform_get_activity_feed')).toBe('Read the activity feed')
    expect(done('platform_update_social_plan')).toBe('Updated the social plan')
    expect(done('platform_list_llms')).toBe('Listed the models')
    expect(done('platform_workspace_stats')).toBe('Checked the workspace stats')
    expect(done('my_custom_tool')).toBe('Used my custom tool')
    expect(done('mcp__tracker__sync-boards')).toBe('Used tracker sync boards')
    expect(done('constructor')).toBe('Used constructor')
  })

  it('never shows an underscore, in any state', () => {
    const names = ['platform_do_new_thing', 'SOME_APP_DO_THING', 'weird__name_', '_', 'camelCaseTool', 'platform_reply_to_ask']
    for (const toolName of names) {
      for (const state of ['running', 'completed', 'error'] as const) {
        const words = toolWords({ toolName, state })
        expect(words, toolName).not.toContain('_')
        expect(words, toolName).toMatch(/^[A-Z]/)
      }
    }
  })
})

describe('toolOwnName', () => {
  it('is the tool itself, or the action a wrapper carried', () => {
    expect(toolOwnName({ toolName: 'platform_get_task' })).toBe('platform_get_task')
    expect(toolOwnName({ toolName: 'composio_execute', input: { action: 'GMAIL_SEND_EMAIL' } })).toBe('GMAIL_SEND_EMAIL')
  })
})

describe('sourceWords', () => {
  it('says where a reply came from in words, and leaves any other label as it was written', () => {
    expect(sourceWords('rag')).toBe('Searched your documents')
    expect(sourceWords('CODEGRAPH')).toBe('Searched your code')
    expect(sourceWords('Auto · background')).toBe('Auto · background')
  })
})
