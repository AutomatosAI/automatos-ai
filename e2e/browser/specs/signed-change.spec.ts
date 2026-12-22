import { randomBytes } from 'crypto'
import { expect, test, type Page } from '@playwright/test'

import {
  LaneExecutor, RESOURCE, TEMPLATE, addPasskeyDevice, approverKeys, makeTicket, removeApproverKey, removeTicket,
} from '../support/executor'

// PRD-316 (@changes): a person approves a change to a customer's system with a passkey, in a real browser, against
// the lane's real backend. Only the Executor is played by hand (support/executor.ts). It adds an Executor to the
// lane's one workspace, so it runs in the step that takes one test at a time, and takes everything away again.

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
const BACKEND_URL = process.env.E2E_BACKEND_URL ?? 'http://localhost:8000'
const SITE = new URL(APP_URL).origin
const UNPROCESSABLE = 422
const LONG_TEST_MS = 180_000

const ticketPage = (id: number) => `/command-center/board?task_id=${id}`
const changeCard = (page: Page) => page.getByTestId('change-card')

async function addApprovalKey(page: Page, name: string): Promise<void> {
  await page.goto('/settings/phones-devices#approval-keys')
  await page.getByRole('button', { name: 'Add an approval key' }).click()
  await page.getByLabel('Name', { exact: true }).fill(name)
  await page.getByRole('button', { name: 'Make the passkey' }).click()
  await page.getByRole('button', { name: 'Use it and add it' }).click()
  await expect(page.getByText('One more step: tell the Executor')).toBeVisible()
  await page.getByRole('button', { name: 'Done' }).click()
}

async function askForTheChange(page: Page): Promise<void> {
  await page.getByTestId('ticket-changes').getByRole('button', { name: 'Ask for a change' }).click()
  const form = page.getByRole('dialog', { name: 'Ask for a change' })
  await form.getByLabel('replicas').fill('12')
  await form.getByLabel('Files').fill('deploy/values.yaml')
  await form.getByLabel('Limit').fill('0.01')
  await form.getByLabel('What it could affect').fill('The payments service only.')
  await form.getByRole('button', { name: 'Ask for a change' }).click()
  await expect(changeCard(page)).toContainText('Waiting for the Executor to write the exact change.')
}

test.describe('a change that a person signs', () => {
  test.setTimeout(LONG_TEST_MS)

  test('is asked for, read, signed with a passkey, and followed to its end', { tag: '@changes' }, async ({ page, request }) => {
    const tag = randomBytes(4).toString('hex')
    const executor = await LaneExecutor.connect(request, `lane-${tag}`)
    const ticket = await makeTicket(request, `Errors since the release ${tag}`)
    try {
      await executor.sayHello([])
      await addPasskeyDevice(page)
      await addApprovalKey(page, `Lane ${tag}`)
      const [key] = await approverKeys(request)

      await page.goto(ticketPage(ticket))
      await askForTheChange(page)
      const { requests: [asked] } = await executor.work()
      await executor.draft(asked)

      // The Executor does not know the key yet, so there is nothing to press.
      await page.reload()
      await expect(changeCard(page)).toContainText('The Executor does not know this key yet')
      await expect(page.getByRole('button', { name: 'Sign and approve' })).toHaveCount(0)

      await executor.sayHello([key])
      await page.reload()
      const facts = page.getByTestId('change-facts')
      await expect(facts).toContainText(RESOURCE)
      await expect(facts).toContainText(TEMPLATE)
      await expect(facts).toContainText('+replicas: 12')
      // A browser may not move the characters of a change about: the style that stops it is really on the page.
      await expect(page.getByTestId('change-diff').first().locator('[data-kind="added"]')).toHaveCSS('unicode-bidi', 'bidi-override')

      // No other way to say yes: the plain approve route refuses this card.
      const { change } = await (await request.get(`${BACKEND_URL}/api/v1/changes/${asked.change_id}`)).json()
      const clicked = await request.post(`${BACKEND_URL}/api/v1/approval-grants/${change.approval_grant_id}/grant`)
      expect(clicked.status()).toBe(UNPROCESSABLE)
      expect((await executor.work()).approved).toEqual([])

      await page.getByRole('button', { name: 'Sign and approve' }).click()
      await expect(page.getByTestId('change-state')).toHaveText('Signed')
      const { approved: [approved] } = await executor.work()
      expect(approved.document).toBe(change.document)
      expect(executor.accepts(approved, key, SITE)).toBe(true)

      for (const status of ['applying', 'applied', 'verified']) await executor.report(approved, status)
      await page.reload()
      await expect(changeCard(page)).toContainText('Applied, and the check passed.')
    } finally {
      for (const { id } of await approverKeys(request)) await removeApproverKey(request, id)
      await removeTicket(request, ticket)
      await executor.disconnect()
    }
  })
})
