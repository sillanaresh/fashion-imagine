import { describe, expect, it } from 'vitest';
import { isServiceProblem } from '../lib/openrouter';

describe('service problems', () => {
  it('tells a refused key, no credit and an outage from a problem with the photos', () => {
    expect([401, 402, 429, 500, 503].every(isServiceProblem)).toBe(true);
    expect([400, 403, 413, 422].some(isServiceProblem)).toBe(false);
  });
});
