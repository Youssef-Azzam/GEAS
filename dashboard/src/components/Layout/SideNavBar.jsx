import React, { useState, useRef } from 'react';
import { useAuth } from '../../context/AuthContext';

const ENABLE_EMPIRICAL_TWIN =
  String(import.meta.env.VITE_ENABLE_EMPIRICAL_TWIN || '').toLowerCase() === '1'
  || String(import.meta.env.VITE_ENABLE_EMPIRICAL_TWIN || '').toLowerCase() === 'true';

const NAV_ITEMS = [
  { tab: 'final-twin', icon: 'grid_view', label: 'Final Twin', href: '/final-twin' },
  { tab: 'v3', icon: 'bolt', label: 'V3 Physical', href: '/final-twin?twin=v3' },
  ...(ENABLE_EMPIRICAL_TWIN
    ? [{ tab: 'empirical-balanced', icon: 'balance', label: 'Empirical', href: '/final-twin?twin=empirical-balanced' }]
    : []),
  { tab: 'advisory-runtime', icon: 'shield', label: 'Advisory', href: '/advisory-runtime' },
];

export const SIDEBAR_COLLAPSED_W = 64;
export const SIDEBAR_EXPANDED_W  = 208;

const SideNavBar = ({ activeTab, onTabSelect }) => {
  const { auth, logout } = useAuth();
  const [hovered, setHovered] = useState(false);
  const [showLogout, setShowLogout] = useState(false);
  const logoutRef = useRef(null);
  const currentPath = window.location.pathname.replace(/\/+$/, '') || '/';
  const currentRoute = `${currentPath}${window.location.search || ''}`;

  const handleNavClick = (item) => {
    if (item.href) {
      window.location.assign(item.href);
      return;
    }
    if (currentPath !== '/') {
      window.location.assign(item.tab === 'overview' ? '/' : `/?tab=${item.tab}`);
      return;
    }
    onTabSelect && onTabSelect(item.tab);
  };

  return (
    <aside
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => { setHovered(false); setShowLogout(false); }}
      style={{
        position: 'fixed',
        left: 0, top: 0,
        height: '100vh',
        width: hovered ? `${SIDEBAR_EXPANDED_W}px` : `${SIDEBAR_COLLAPSED_W}px`,
        transition: 'width 0.22s cubic-bezier(0.4, 0, 0.2, 1)',
        overflow: 'hidden',
        zIndex: 3000,
        display: 'flex',
        flexDirection: 'column',
        background: '#0a0e14',
        borderRight: '1px solid rgba(66, 70, 85, 0.15)',
        whiteSpace: 'nowrap',
      }}
    >
      {/* ── Brand / Logo ─────────────────────────── */}
      <div style={{
        padding: '20px', minHeight: '64px',
        display: 'flex', alignItems: 'center', gap: '10px',
        overflow: 'hidden', marginBottom: '8px',
      }}>
        <div style={{
          width: 24, height: 24, borderRadius: '6px',
          background: 'linear-gradient(135deg, #b0c6ff, #558dff)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          flexShrink: 0,
        }}>
          <span className="material-symbols-outlined" style={{ color: '#002d6e', fontSize: '14px' }}>bolt</span>
        </div>
        <div style={{
          opacity: hovered ? 1 : 0,
          transform: hovered ? 'translateX(0)' : 'translateX(-8px)',
          transition: 'opacity 0.15s, transform 0.15s',
          overflow: 'hidden',
        }}>
          <div style={{ fontSize: 14, fontWeight: 700, color: '#dfe2eb', lineHeight: 1.2 }}>Grid Control</div>
          <div style={{ fontSize: 9, letterSpacing: '0.12em', color: '#c2c6d7', opacity: 0.6, textTransform: 'uppercase' }}>
            Station 7-Delta
          </div>
        </div>
      </div>

      {/* ── Navigation ───────────────────────────── */}
      <nav style={{ flex: 1 }}>
        {NAV_ITEMS.map((item) => {
          const { tab, icon, label, href } = item;
          const active = activeTab === tab || (href && (currentRoute === href || (!href.includes('?') && currentPath === href && !window.location.search)));
          return (
            <div
              key={tab}
              onClick={() => handleNavClick(item)}
              title={!hovered ? label : undefined}
              style={{
                display: 'flex', alignItems: 'center', gap: 12,
                padding: '10px 20px', cursor: 'pointer',
                color: active ? '#b0c6ff' : '#c2c6d7',
                background: active ? '#262a31' : 'transparent',
                borderRight: `2px solid ${active ? '#b0c6ff' : 'transparent'}`,
                fontWeight: active ? 600 : 400, fontSize: 12,
                transition: 'background 0.15s, color 0.15s',
                userSelect: 'none',
              }}
              onMouseEnter={e => { if (!active) { e.currentTarget.style.background = '#31353c'; e.currentTarget.style.color = '#dfe2eb'; } }}
              onMouseLeave={e => { if (!active) { e.currentTarget.style.background = 'transparent'; e.currentTarget.style.color = '#c2c6d7'; } }}
            >
              <span className="material-symbols-outlined" style={{ fontSize: 20, flexShrink: 0, lineHeight: 1 }}>{icon}</span>
              <span style={{ opacity: hovered ? 1 : 0, transform: hovered ? 'translateX(0)' : 'translateX(-6px)', transition: 'opacity 0.14s, transform 0.14s' }}>
                {label}
              </span>
            </div>
          );
        })}
      </nav>

      {/* ── Operator badge + logout ───────────────── */}
      <div style={{ position: 'relative' }}>
        {/* Logout popup — appears above the badge when toggled */}
        {showLogout && (
          <div
            ref={logoutRef}
            style={{
              position: 'absolute', bottom: '100%', left: 0, right: 0,
              background: '#13161d', borderTop: '1px solid rgba(66,70,85,0.25)',
              padding: '6px 0',
            }}
          >
            <button
              onClick={() => { logout(); setShowLogout(false); }}
              style={{
                width: '100%', display: 'flex', alignItems: 'center', gap: 10,
                padding: '8px 20px', background: 'none', border: 'none',
                color: '#ffb4ab', fontSize: 12, fontWeight: 600,
                cursor: 'pointer', textAlign: 'left', textTransform: 'uppercase',
                letterSpacing: '0.05em', transition: 'background 0.15s',
              }}
              onMouseEnter={e => e.currentTarget.style.background = 'rgba(255,180,171,0.08)'}
              onMouseLeave={e => e.currentTarget.style.background = 'none'}
            >
              <span className="material-symbols-outlined" style={{ fontSize: 16, flexShrink: 0 }}>logout</span>
              <span style={{ opacity: hovered ? 1 : 0, transition: 'opacity 0.14s' }}>Sign Out</span>
            </button>
          </div>
        )}

        {/* Main badge row */}
        <div
          title={!hovered ? 'Operator options' : undefined}
          onClick={() => setShowLogout(s => !s)}
          style={{
            padding: '16px 20px',
            borderTop: '1px solid rgba(66, 70, 85, 0.15)',
            display: 'flex', alignItems: 'center', gap: 10,
            overflow: 'hidden', cursor: 'pointer',
            transition: 'background 0.15s',
          }}
          onMouseEnter={e => e.currentTarget.style.background = '#262a31'}
          onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
        >
          <img
            alt="Operator"
            src="https://lh3.googleusercontent.com/aida-public/AB6AXuCY2FfR3pjbWZn-t6IO59D1u8Wf7Tc7Gl7GcaLy58zS3lnuNcIRQ-Dje-qCX6fRXyCt7nmRT7uANt9A-bDi7OZmF541tgRl-v-e4YDgAKf0iksD1jYDwzTIK306EhP1NhEtSo0lr0ZKCapSDGtv68rF043uIiyME6d6lvll9BeOAeYmJjiPQQw1h1PyZAZi8HvwNQW5-BLQSwObHf4ts8I5eJm27Zv3o_ieMwc1ihsUkax_SQLjPyMwNFg3yTNor9Y1m4XSXKlyhdpO"
            style={{ width: 32, height: 32, borderRadius: '6px', objectFit: 'cover', flexShrink: 0 }}
          />
          <div style={{
            opacity: hovered ? 1 : 0,
            transform: hovered ? 'translateX(0)' : 'translateX(-6px)',
            transition: 'opacity 0.14s, transform 0.14s',
            flex: 1, overflow: 'hidden',
          }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: '#dfe2eb' }}>
              {auth?.operatorId || 'OPERATOR_09'}
            </div>
            <div style={{ fontSize: 10, color: '#b0c6ff', opacity: 0.8, fontFamily: 'monospace' }}>
              {(auth?.role || 'operator').toUpperCase()} ROLE
            </div>
          </div>
          {/* Chevron indicator */}
          <span
            className="material-symbols-outlined"
            style={{
              fontSize: 14, color: '#64748b', flexShrink: 0,
              opacity: hovered ? 1 : 0, transition: 'opacity 0.14s, transform 0.2s',
              transform: showLogout ? 'rotate(180deg)' : 'rotate(0deg)',
            }}
          >
            expand_less
          </span>
        </div>
      </div>
    </aside>
  );
};

export default SideNavBar;
