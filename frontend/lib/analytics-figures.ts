/**
 * How the Analytics page writes its figures (PRD-315 2.33, 3.5), in one place for every tab:
 * - money is rounded to the cent; a price per request or per 1,000 tokens keeps up to four decimals;
 * - a figure that could not be read is a dash, never 0 and never "$0.00". A zero that was read is shown as 0.
 */

/** What a figure shows when it could not be read, or when there is nothing to show. */
export const DASH = '—'

const LOCALE = 'en-US'
const USD = { style: 'currency', currency: 'USD' } as const
const MONEY = new Intl.NumberFormat(LOCALE, USD)
const UNIT_PRICE_DIGITS = 4
const UNIT_PRICE = new Intl.NumberFormat(LOCALE, { ...USD, maximumFractionDigits: UNIT_PRICE_DIGITS })
const ONE_CENT = 0.01
const SMALLEST_UNIT_PRICE = 0.0001
const MILLION = 1_000_000
const THOUSAND = 1_000

type Figure = number | null | undefined

function isNumber(value: Figure): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

/** An amount of money: "$6.85", "$1,204.00". One below a cent is "<$0.01", so a real cost never reads as nothing. */
export function formatMoney(amount: Figure): string {
  if (!isNumber(amount)) return DASH
  return amount > 0 && amount < ONE_CENT ? '<$0.01' : MONEY.format(amount)
}

/** A price for one request or for 1,000 tokens: "$0.0042", "$0.15". */
export function formatUnitPrice(price: Figure): string {
  if (!isNumber(price)) return DASH
  return price > 0 && price < SMALLEST_UNIT_PRICE ? '<$0.0001' : UNIT_PRICE.format(price)
}

/** A count, shortened from a thousand up: "940", "1.2K", "3.4M". */
export function formatCount(count: Figure): string {
  if (!isNumber(count)) return DASH
  if (count >= MILLION) return `${(count / MILLION).toFixed(1)}M`
  if (count >= THOUSAND) return `${(count / THOUSAND).toFixed(1)}K`
  return count.toFixed(0)
}

/** A share from 0 to 100: "82%". */
export function formatPercent(share: Figure): string {
  return isNumber(share) ? `${share.toFixed(0)}%` : DASH
}

/** `text`, or a dash when the read it comes from failed. */
export function unlessUnread<T extends string | number>(failed: boolean | undefined, text: T): T | string {
  return failed ? DASH : text
}
