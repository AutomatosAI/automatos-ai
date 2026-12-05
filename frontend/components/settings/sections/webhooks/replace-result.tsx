"use client";

/**
 * PRD-293 US-409 (D22) — after Replace address: the new address, shown here once with Copy, a line saying the old
 * one has stopped working, and each channel's outcome with the server's sentence for it. A channel whose step
 * failed says so, and the replace stands. Done closes it.
 */
import { OUTLINE_BUTTON, StateChip, type ChipTone } from "@/components/settings/parts/chips";
import { SideCard } from "@/components/settings/parts/section-frame";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { WebhookAddressChannelOutcome, WebhookAddressOutcome } from "@/lib/settings/webhook-address";
import {
  NEW_ADDRESS_LINE, OLD_ADDRESS_STOPPED, OUTCOME_WORDS, REPLACE_STANDS, RESULT_DONE, RESULT_TITLE,
} from "./copy";
import { CopyButton } from "./copy-button";
import type { ReplaceResult } from "./use-replace-address";

const LINE_CLASS = "m-0 text-[12.5px] leading-normal text-muted-foreground";
const FAILED: WebhookAddressOutcome = "failed";
const OUTCOME_TONES: Readonly<Record<WebhookAddressOutcome, ChipTone>> = {
  re_registered: "resting",
  must_reconnect: "info",
  failed: "warning",
};

function OutcomeItem({ channel }: { readonly channel: WebhookAddressChannelOutcome }) {
  return (
    <li className="flex flex-col gap-1" data-testid={`webhook-replace-outcome-${channel.id}`} data-outcome={channel.outcome}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[13px] font-medium text-foreground">{channel.name}</span>
        <StateChip tone={OUTCOME_TONES[channel.outcome]}>{OUTCOME_WORDS[channel.outcome]}</StateChip>
      </div>
      <p className={LINE_CLASS}>{channel.note}</p>
    </li>
  );
}

export interface ReplaceResultCardProps {
  readonly result: ReplaceResult;
  readonly onDone: () => void;
}

export function ReplaceResultCard({ result, onDone }: ReplaceResultCardProps) {
  const anyFailed = result.channels.some((channel) => channel.outcome === FAILED);
  return (
    <SideCard title={RESULT_TITLE} testId="webhook-replace-result">
      <p role="status" className="m-0 text-[13px] font-medium leading-normal text-foreground">{OLD_ADDRESS_STOPPED}</p>
      {result.address && (
        <div className="flex items-center gap-2">
          <Input readOnly value={result.address} aria-label={RESULT_TITLE} className="font-mono text-xs" />
          <CopyButton text={result.address} />
        </div>
      )}
      <p className={LINE_CLASS}>{NEW_ADDRESS_LINE}</p>
      {result.channels.length > 0 && (
        <ul className="m-0 flex list-none flex-col gap-2.5 p-0">
          {result.channels.map((channel) => <OutcomeItem key={channel.id} channel={channel} />)}
        </ul>
      )}
      {anyFailed && <p className={LINE_CLASS}>{REPLACE_STANDS}</p>}
      <div className="flex">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onDone}>{RESULT_DONE}</Button>
      </div>
    </SideCard>
  );
}
