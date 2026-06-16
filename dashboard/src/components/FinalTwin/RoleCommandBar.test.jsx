import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';

import RoleCommandBar from './RoleCommandBar';

describe('RoleCommandBar access labels', () => {
  it('marks admin as access-required for guest sessions', () => {
    const html = renderToStaticMarkup(
      <RoleCommandBar
        roleMode="grid_operator"
        onRoleModeChange={() => {}}
        auth={{
          displayName: 'Guest Viewer',
          role: 'guest',
          permissions: ['read:dashboard', 'read:grid', 'read:ev'],
        }}
      />,
    );

    expect(html).toContain('Public guest access stays');
    expect(html).toContain('Admin');
    expect(html).toContain('Access required');
  });

  it('keeps admin switch available for elevated sessions', () => {
    const html = renderToStaticMarkup(
      <RoleCommandBar
        roleMode="grid_operator"
        onRoleModeChange={() => {}}
        auth={{
          displayName: 'Operator Admin',
          role: 'operator',
          permissions: ['read:dashboard', 'read:grid', 'read:qa', 'read:raw', 'read:ev', 'simulate'],
        }}
      />,
    );

    expect(html).toContain('Operator Admin');
    expect(html).toContain('Switch');
    expect(html).not.toContain('Admin requires elevated access');
  });
});
