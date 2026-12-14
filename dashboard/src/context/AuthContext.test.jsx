import { describe, expect, it } from 'vitest';

import { createPublicGuestSession, isBrowserGuestToken } from './AuthContext';

describe('AuthContext guest access', () => {
  it('creates a browser-issued restricted guest session', () => {
    const session = createPublicGuestSession();

    expect(session.role).toBe('guest');
    expect(session.displayName).toBe('Guest Viewer');
    expect(session.authSource).toBe('public-guest');
    expect(session.permissions).toEqual(['read:dashboard', 'read:grid', 'read:ev']);
    expect(session.permissions).not.toContain('read:raw');
    expect(session.permissions).not.toContain('read:qa');
    expect(isBrowserGuestToken(session.token)).toBe(true);
  });
});
