import { render, screen, fireEvent } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useForm, FormProvider } from 'react-hook-form'
import { PlaybookScheduleConfig } from '../playbook-schedule-config'
import type { PlaybookFormValues } from '../create-playbook-modal'
import { describe, it, expect, vi } from 'vitest'

// Wrapper that provides react-hook-form context with default schedule_config
function Wrapper({
  defaultType = 'manual',
  cronExpression = '',
  webhookId,
  enabled,
  timezone,
  children,
}: {
  defaultType?: string
  cronExpression?: string
  webhookId?: string
  enabled?: boolean
  timezone?: string
  children?: React.ReactNode
}) {
  const methods = useForm<PlaybookFormValues>({
    defaultValues: {
      name: 'Test Playbook',
      description: 'Test',
      inputs: '{}',
      outputs: '{}',
      steps: [],
      execution_config: {
        mode: 'sequential',
        max_retries: 1,
        timeout_per_step: 120000,
        total_timeout: 600000,
        auto_learning: true,
        parallel_limit: 5,
        memory_isolation: 'shared',
      },
      schedule_config: {
        type: defaultType,
        cron_expression: cronExpression,
        trigger_config: {},
        ...(enabled === undefined ? {} : { enabled }),
        ...(timezone === undefined ? {} : { timezone }),
      },
    },
  })

  return (
    <FormProvider {...methods}>
      <PlaybookScheduleConfig webhookId={webhookId} />
    </FormProvider>
  )
}

// ---------------------------------------------------------------------------
// Schedule type buttons
// ---------------------------------------------------------------------------

describe('PlaybookScheduleConfig', () => {
  it('renders all three schedule types', () => {
    render(<Wrapper />)

    expect(screen.getByText('Manual')).toBeInTheDocument()
    expect(screen.getByText('Scheduled')).toBeInTheDocument()
    expect(screen.getByText('Triggered')).toBeInTheDocument()
  })

  it('manual is default', () => {
    render(<Wrapper />)

    // Manual section content should be visible
    expect(screen.getByText(/runs only when you start it/i)).toBeInTheDocument()
  })

  it.each(['manual', 'cron', 'trigger'])('says Playbook, never recipe, when it is %s (PRD-315 8.4)', (type) => {
    const { container } = render(<Wrapper defaultType={type} />)

    expect(container.textContent).toMatch(/\S/)
    expect(container.textContent).not.toMatch(/recipe/i)
  })

  // ---------------------------------------------------------------------------
  // Cron UI
  // ---------------------------------------------------------------------------

  it('clicking Scheduled shows cron UI', async () => {
    render(<Wrapper />)

    const scheduledBtn = screen.getByText('Scheduled')
    await userEvent.click(scheduledBtn)

    // Quick Picks dropdown should appear
    expect(screen.getByText('Quick Picks')).toBeInTheDocument()
    // Cron Expression input should appear
    expect(screen.getByText('Cron Expression')).toBeInTheDocument()
  })

  it('quick pick sets cron expression', async () => {
    render(<Wrapper defaultType="cron" />)

    // Select "Daily at 9am" from the dropdown
    const select = screen.getByRole('combobox') as HTMLSelectElement
    await userEvent.selectOptions(select, '0 9 * * *')

    // The cron input should now have the value
    const cronInput = screen.getByPlaceholderText('0 9 * * 1-5') as HTMLInputElement
    expect(cronInput.value).toBe('0 9 * * *')
  })

  it.each([
    ['0 9 * * *', 'Every day at 09:00'],
    ['*/15 * * * *', 'Every 15 minutes'],
    ['0 9 * * 0', 'Sundays at 09:00'],
    ['0 9,17 * * *', 'Every day at 09:00 and 17:00'],
    ['0 9 1 * *', 'On the 1st of every month at 09:00'],
  ])('says when %s runs, and does not call it invalid', (cronExpression, words) => {
    render(<Wrapper defaultType="cron" cronExpression={cronExpression} />)

    expect(screen.getByText('When it runs')).toBeInTheDocument()
    expect(screen.getByText(words)).toBeInTheDocument()
    expect(screen.queryByText(/invalid cron/i)).not.toBeInTheDocument()
  })

  it('names the zone of a stored timer that is not the reader\'s', () => {
    const elsewhere = Intl.DateTimeFormat().resolvedOptions().timeZone === 'Asia/Tokyo' ? 'Europe/London' : 'Asia/Tokyo'
    render(<Wrapper defaultType="cron" cronExpression="0 9 * * *" timezone={elsewhere} />)

    expect(screen.getByText(`Every day at 09:00, ${elsewhere.split('/')[1]} time`)).toBeInTheDocument()
  })

  it('says nothing of a timer it has no words for, and does not call it invalid', () => {
    render(<Wrapper defaultType="cron" cronExpression="*/7 8-18 * * *" />)

    expect(screen.queryByText('When it runs')).not.toBeInTheDocument()
    expect(screen.queryByText(/invalid cron/i)).not.toBeInTheDocument()
  })

  it.each(['not-valid', '@daily', '0 9 * *'])('invalid cron %s shows error message', (cronExpression) => {
    render(<Wrapper defaultType="cron" cronExpression={cronExpression} />)

    expect(screen.getByText(/invalid cron/i)).toBeInTheDocument()
    expect(screen.queryByText('When it runs')).not.toBeInTheDocument()
  })

  it('has a "Timer is on" switch that shows and changes whether the timer runs (PRD-319 US-103)', async () => {
    render(<Wrapper defaultType="cron" cronExpression="0 9 * * *" enabled={false} />)

    const timer = screen.getByRole('switch', { name: 'Timer is on' })
    expect(timer).not.toBeChecked()
    expect(screen.queryByText('When it runs')).not.toBeInTheDocument()
    await userEvent.click(timer)

    expect(timer).toBeChecked()
    expect(screen.getByText('When it runs')).toBeInTheDocument()
  })

  // ---------------------------------------------------------------------------
  // Trigger/Webhook UI
  // ---------------------------------------------------------------------------

  it('clicking Triggered shows webhook UI', async () => {
    render(<Wrapper />)

    const triggerBtn = screen.getByText('Triggered')
    await userEvent.click(triggerBtn)

    // Webhook URL section header should appear
    expect(screen.getByText('Webhook URL')).toBeInTheDocument()
  })

  it('webhook URL shown when webhookId provided', async () => {
    render(<Wrapper defaultType="trigger" webhookId="abc123" />)

    // Should render the full webhook URL
    const urlInput = screen.getByDisplayValue(/\/api\/webhooks\/recipe\/abc123/) as HTMLInputElement
    expect(urlInput).toBeInTheDocument()
  })
})
