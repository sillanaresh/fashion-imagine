/**
 * A second limit, for scripts that ignore cookies. It counts the pictures asked for from one
 * network address each day. The count lives in the memory of one server process, so it slows a
 * loop down but is no guarantee. A spending limit on the OpenRouter key is the real one.
 */
export const REQUESTS_PER_ADDRESS = 30;

let countedDay = '';
const counts = new Map<string, number>();

/** Uses one of today's turns for this address. Returns false when there is none left. */
export function takeTurn(address: string, today: string) {
  if (today !== countedDay) {
    countedDay = today;
    counts.clear();
  }

  const used = counts.get(address) ?? 0;
  if (used >= REQUESTS_PER_ADDRESS) {
    return false;
  }

  counts.set(address, used + 1);
  return true;
}
