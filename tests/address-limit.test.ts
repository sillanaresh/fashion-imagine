import { describe, expect, it } from 'vitest';
import { REQUESTS_PER_ADDRESS, takeTurn } from '../lib/address-limit';

describe('address limit', () => {
  it('stops one address after its turns, leaves others alone, and starts again the next day', () => {
    for (let i = 0; i < REQUESTS_PER_ADDRESS; i++) {
      expect(takeTurn('192.0.2.1', '2026-12-24')).toBe(true);
    }

    expect(takeTurn('192.0.2.1', '2026-12-24')).toBe(false);
    expect(takeTurn('192.0.2.2', '2026-12-24')).toBe(true);
    expect(takeTurn('192.0.2.1', '2026-12-25')).toBe(true);
  });
});
