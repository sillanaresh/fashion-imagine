import { describe, expect, it } from 'vitest';
import { countPicturesToday, getUtcDayKey, secondsUntilNextUtcDay } from '../lib/device-guardrails';

describe('device guardrail helpers', () => {
  it('counts only the pictures made today', () => {
    expect(countPicturesToday('2026-12-24:3', '2026-12-24')).toBe(3);
    expect(countPicturesToday('2026-12-23:10', '2026-12-24')).toBe(0);
    expect(countPicturesToday(undefined, '2026-12-24')).toBe(0);
    expect(countPicturesToday('2026-12-24:-5', '2026-12-24')).toBe(0);
  });

  it('uses UTC day keys for daily generation limits', () => {
    expect(getUtcDayKey(new Date('2026-06-02T23:59:59.000Z'))).toBe('2026-06-02');
    expect(getUtcDayKey(new Date('2026-06-03T00:00:00.000Z'))).toBe('2026-06-03');
  });

  it('computes cookie lifetime until the next UTC day', () => {
    expect(secondsUntilNextUtcDay(new Date('2026-06-02T23:59:30.000Z'))).toBe(60);
    expect(secondsUntilNextUtcDay(new Date('2026-06-02T12:00:00.000Z'))).toBe(43200);
  });
});
