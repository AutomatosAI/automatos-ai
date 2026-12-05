"use client";

/**
 * PRD-293 US-409 — the side column of Settings → API keys: how many keys are in use, of each kind, and that a
 * key's value is shown once. Read only; nothing here takes part in Save.
 */
import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { SideCard } from "@/components/settings/parts/section-frame";
import { isUsable } from "./api-key-format";
import { FACTS_TITLE, SHOWN_ONCE_LINE, SHOWN_ONCE_TITLE, inUseLine, stoppedLine } from "./copy";

const FACT = "m-0 text-[13.5px] font-medium text-foreground";
const LINE = "m-0 text-[13px] leading-normal text-muted-foreground";

export function KeyFacts({ keys }: { readonly keys: readonly SdkApiKey[] }) {
  const usable = keys.filter(isUsable);
  const server = usable.filter((key) => key.key_type === "server").length;
  const stopped = stoppedLine(keys.length - usable.length);
  return (
    <>
      <SideCard title={FACTS_TITLE} testId="api-keys-facts">
        <p className={FACT}>{inUseLine(server, usable.length - server)}</p>
        {stopped && <p className={LINE}>{stopped}</p>}
      </SideCard>
      <SideCard title={SHOWN_ONCE_TITLE} testId="api-keys-shown-once">
        <p className={LINE}>{SHOWN_ONCE_LINE}</p>
      </SideCard>
    </>
  );
}
