import React, { useState, useEffect, useRef } from 'react';
import { useAuth, SECRET_CODE } from '../../context/AuthContext';
import LoginRobotHero from './LoginRobotHero';

// ── Config ─────────────────────────────────────────────────────────────────────
const EMAILJS_SERVICE_ID  = import.meta.env.VITE_EMAILJS_SERVICE_ID || '';
const EMAILJS_TEMPLATE_ID = import.meta.env.VITE_EMAILJS_TEMPLATE_ID || '';
const ADMIN_EMAIL         = import.meta.env.VITE_ADMIN_EMAIL || '';
// Empty base keeps calls same-origin (e.g. /api/*), so Nginx can proxy in production.
const SIGNAL_SERVER       = '';

const VIEWS = { LOGIN: 'login', RECOVER: 'recover', APPROVE: 'approve' };

// ── LoginPage ─────────────────────────────────────────────────────────────────
const LoginPage = () => {
  const { login, loginAsGuest, authError } = useAuth();

  const [view, setView]             = useState(VIEWS.LOGIN);
  const [operatorId, setOperatorId] = useState('');
  const [authKey, setAuthKey]       = useState('');
  const [remember, setRemember]     = useState(false);
  const [error, setError]           = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [shaking, setShaking]       = useState(false);

  // Emergency signaling states
  const [emergencyStatus, setEmergencyStatus] = useState('idle');
  // idle | requesting | waiting | approved | email_error | server_error
  const [requestId, setRequestId]   = useState(null);
  const pollRef                     = useRef(null);

  // Approve view states (admin side)
  const [approveId, setApproveId]     = useState(null);
  const [approveStatus, setApproveStatus] = useState('approving'); // approving | done | error

  const shake = () => { setShaking(true); setTimeout(() => setShaking(false), 600); };

  const handleLocalAccess = async () => {
    setError('');
    setSubmitting(true);
    const success = await login(operatorId.trim() || 'OPERATOR_ADMIN', authKey.trim() || SECRET_CODE, true);
    setSubmitting(false);
    if (!success) {
      setError(authError || 'LOCAL ACCESS FAILED');
      shake();
    }
  };

  const handleGuestAccess = async () => {
    setError('');
    setSubmitting(true);
    const success = await loginAsGuest();
    setSubmitting(false);
    if (!success) {
      setError(authError || 'GUEST DEMO ACCESS UNAVAILABLE');
      shake();
    }
  };

  // ── Detect ?approve_id in URL (Admin's device) ─────────────────────────────
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const id = params.get('approve_id');
    if (id) {
      // Clean the URL immediately
      window.history.replaceState({}, '', window.location.pathname);
      setApproveId(id);
      setView(VIEWS.APPROVE);

      // Call the server to approve this request
      fetch(`${SIGNAL_SERVER}/api/approve-request`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ requestId: id }),
      })
        .then(r => { if (!r.ok) throw new Error(); setApproveStatus('done'); })
        .catch(() => setApproveStatus('error'));
    }
  }, []);

  // ── Cleanup polling on unmount ─────────────────────────────────────────────
  useEffect(() => {
    return () => { if (pollRef.current) clearInterval(pollRef.current); };
  }, []);

  // ── Form submit ────────────────────────────────────────────────────────────
  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setSubmitting(true);
    const success = await login(operatorId.trim(), authKey.trim(), remember);
    setSubmitting(false);
    if (!success) {
      setError(authError || (view === VIEWS.RECOVER
        ? 'RECOVERY FAILED - INVALID CIPHER'
        : 'AUTHORIZATION FAILED - INVALID CREDENTIALS'));
      shake();
    }
  };

  // ── Emergency: request → email → poll ─────────────────────────────────────
  const handleEmergency = async () => {
    if (emergencyStatus !== 'idle') return;
    setEmergencyStatus('requesting');
    setError('');

    let rid;
    try {
      const res  = await fetch(`${SIGNAL_SERVER}/api/request-access`, { method: 'POST' });
      const data = await res.json();
      rid = data.requestId;
      setRequestId(rid);
    } catch {
      setEmergencyStatus('server_error');
      setTimeout(() => setEmergencyStatus('idle'), 5000);
      return;
    }

    // Build the approval link for the admin
    const approveLink = `${window.location.origin}${window.location.pathname}?approve_id=${rid}`;

    // Send email via EmailJS
    if (!EMAILJS_SERVICE_ID || !EMAILJS_TEMPLATE_ID || !ADMIN_EMAIL || !window.emailjs) {
      setEmergencyStatus('email_error');
      setTimeout(() => setEmergencyStatus('idle'), 5000);
      return;
    }
    try {
      await window.emailjs.send(EMAILJS_SERVICE_ID, EMAILJS_TEMPLATE_ID, {
        operator_id: operatorId.trim() || 'UNKNOWN',
        email:       ADMIN_EMAIL,
        magic_link:  approveLink,
      });
    } catch (err) {
      console.error('EmailJS error:', err);
      setEmergencyStatus('email_error');
      setTimeout(() => setEmergencyStatus('idle'), 5000);
      return;
    }

    // Start polling for approval
    setEmergencyStatus('waiting');
    pollRef.current = setInterval(async () => {
      try {
        const res  = await fetch(`${SIGNAL_SERVER}/api/check-status?id=${rid}`);
        if (!res.ok) return; // server error, keep trying
        const data = await res.json();
        if (data.status === 'approved') {
          clearInterval(pollRef.current);
          pollRef.current = null;
          setEmergencyStatus('approved');
          // Short delay so the user sees the "approved" state before logging in
          setTimeout(() => login(operatorId.trim() || 'OPERATOR_ADMIN', SECRET_CODE, remember), 1000);
        }
      } catch { /* keep polling */ }
    }, 2000);
  };

  // ── Shared styles ──────────────────────────────────────────────────────────
  const inputStyle = {
    width: '100%', background: '#0c0e11', border: 'none',
    borderBottom: '2px solid transparent', color: '#e2e2e6',
    fontFamily: 'monospace', fontSize: '0.875rem',
    padding: '0.75rem 0.75rem 0.75rem 2.5rem',
    outline: 'none', boxSizing: 'border-box', transition: 'border-color 0.2s',
  };
  const iconStyle = {
    position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)',
    fontSize: '16px', color: '#454652',
  };
  const isRecovery  = view === VIEWS.RECOVER;
  const accentColor = isRecovery ? '#edb1ff' : '#60d4fb';

  // ── Emergency button label & colour ───────────────────────────────────────
  const emergencyMeta = {
    idle:         { label: 'Request Emergency Access', color: '#ffb4ab', icon: 'emergency_home', pulse: false },
    requesting:   { label: 'Contacting Server…',       color: '#94a3b8', icon: 'sync', pulse: true  },
    waiting:      { label: `Waiting for Admin… (${requestId})`, color: '#60d4fb', icon: 'hourglass_top', pulse: true  },
    approved:     { label: 'Access Granted!',           color: '#4ade80', icon: 'verified',       pulse: false },
    email_error:  { label: 'Email Failed — Try Again',  color: '#fb923c', icon: 'mail_off',       pulse: false },
    server_error: { label: 'Server Offline — Try Again',color: '#fb923c', icon: 'cloud_off',      pulse: false },
  }[emergencyStatus];

  // =========================================================================
  // ── Approve View (Admin's device) ─────────────────────────────────────────
  // =========================================================================
  if (view === VIEWS.APPROVE) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center', background: '#111316', flexDirection: 'column', gap: '1.5rem', fontFamily: "'Inter', sans-serif" }}>
        <div style={{ textAlign: 'center', padding: '2rem', background: 'rgba(26,28,31,0.8)', backdropFilter: 'blur(20px)', borderLeft: '2px solid rgba(96,212,251,0.4)', maxWidth: 400, width: '90%' }}>
          {approveStatus === 'approving' && (
            <>
              <span className="material-symbols-outlined" style={{ fontSize: 48, color: '#60d4fb', animation: 'spin 1s linear infinite', display: 'block', marginBottom: '1rem' }}>sync</span>
              <p style={{ color: '#e2e2e6', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', margin: 0 }}>Granting Access…</p>
              <p style={{ color: '#8f909e', fontSize: '0.75rem', marginTop: '0.5rem' }}>Request ID: {approveId}</p>
            </>
          )}
          {approveStatus === 'done' && (
            <>
              <span className="material-symbols-outlined" style={{ fontSize: 48, color: '#4ade80', display: 'block', marginBottom: '1rem' }}>verified</span>
              <p style={{ color: '#4ade80', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', margin: 0 }}>Access Granted</p>
              <p style={{ color: '#8f909e', fontSize: '0.75rem', marginTop: '0.5rem', marginBottom: '1.5rem' }}>The requesting terminal will now log in automatically.</p>
              <button
                onClick={() => setView(VIEWS.LOGIN)}
                style={{ background: 'none', border: '1px solid rgba(96,212,251,0.3)', color: '#60d4fb', padding: '0.5rem 1.5rem', cursor: 'pointer', fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.08em' }}
              >
                Return to Login
              </button>
            </>
          )}
          {approveStatus === 'error' && (
            <>
              <span className="material-symbols-outlined" style={{ fontSize: 48, color: '#ffb4ab', display: 'block', marginBottom: '1rem' }}>error</span>
              <p style={{ color: '#ffb4ab', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', margin: 0 }}>Grant Failed</p>
              <p style={{ color: '#8f909e', fontSize: '0.75rem', marginTop: '0.5rem', marginBottom: '1.5rem' }}>The server may be offline or the request has expired.</p>
              <button
                onClick={() => setView(VIEWS.LOGIN)}
                style={{ background: 'none', border: '1px solid rgba(255,180,171,0.3)', color: '#ffb4ab', padding: '0.5rem 1.5rem', cursor: 'pointer', fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.08em' }}
              >
                Return to Login
              </button>
            </>
          )}
        </div>
        <style>{`@keyframes spin { from{transform:rotate(0deg)} to{transform:rotate(360deg)} }`}</style>
      </div>
    );
  }

  // =========================================================================
  // ── Main Login / Recovery View ────────────────────────────────────────────
  // =========================================================================
  return (
    <div
      className="min-h-screen flex flex-col"
      style={{ fontFamily: "'Inter', sans-serif", backgroundColor: '#111316', color: '#e2e2e6', backgroundImage: 'radial-gradient(#60d4fb15 1px, transparent 1px)', backgroundSize: '40px 40px' }}
    >
      <div className="fixed inset-0 z-0 pointer-events-none overflow-hidden">
        <div style={{ position: 'absolute', top: '25%', right: '-25%', width: 600, height: 600, background: 'rgba(96,212,251,0.05)', borderRadius: '50%', filter: 'blur(120px)' }} />
        <div style={{ position: 'absolute', bottom: '-25%', left: '-25%', width: 500, height: 500, background: 'rgba(237,177,255,0.05)', borderRadius: '50%', filter: 'blur(100px)' }} />
      </div>

      <main className="login-page-shell relative z-10 flex-grow px-4 py-5 sm:px-6">
        <div className="login-card-column" style={{ width: '100%', maxWidth: 460, display: 'flex', flexDirection: 'column', gap: '1rem' }}>

          {/* Brand */}
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', textAlign: 'center', gap: '0.5rem' }}>
            <div style={{ marginBottom: '0.35rem', width: 42, height: 42, display: 'flex', alignItems: 'center', justifyContent: 'center', borderRadius: '0.125rem', background: '#1e2023', border: '1px solid rgba(96,212,251,0.2)' }}>
              <span className="material-symbols-outlined" style={{ color: '#60d4fb', fontSize: '28px', fontVariationSettings: "'FILL' 1" }}>terminal</span>
            </div>
            <h1 style={{ fontFamily: "'Inter', sans-serif", fontSize: '1.2rem', fontWeight: 800, letterSpacing: '0.12em', color: '#60d4fb', textTransform: 'uppercase', margin: 0 }}>
              GEAS OPERATOR CORE
            </h1>
            <p style={{ fontSize: '0.6875rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: 'rgba(197,197,212,0.6)', margin: 0 }}>
              {isRecovery ? 'RECOVERY MODE // ENTER EMERGENCY CIPHER' : 'SECURE ACCESS GATEWAY // PORTAL AUTH-v4.2'}
            </p>
          </div>

          {/* Card */}
          <div style={{
            background: 'rgba(26,28,31,0.7)', backdropFilter: 'blur(20px)',
            borderLeft: `1px solid ${isRecovery ? 'rgba(237,177,255,0.4)' : 'rgba(96,212,251,0.3)'}`,
            padding: '1.25rem', boxShadow: '0 0 50px 0 rgba(0,0,0,0.5)',
            animation: shaking ? 'shake 0.5s ease' : 'none', transition: 'border-left-color 0.3s',
          }}>
            <style>{`
              @keyframes shake { 0%,100%{transform:translateX(0)} 20%{transform:translateX(-8px)} 40%{transform:translateX(8px)} 60%{transform:translateX(-5px)} 80%{transform:translateX(5px)} }
              @keyframes pulse-anim { 0%,100%{opacity:1} 50%{opacity:0.35} }
            `}</style>

            {/* Recovery banner */}
            {isRecovery && (
              <div style={{ marginBottom: '1.5rem', padding: '0.75rem', background: 'rgba(237,177,255,0.08)', borderLeft: '2px solid rgba(237,177,255,0.5)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <span className="material-symbols-outlined" style={{ color: '#edb1ff', fontSize: '16px' }}>lock_open</span>
                <span style={{ fontSize: '0.6875rem', color: '#edb1ff', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  Recovery Mode — Enter your ID + Emergency Cipher
                </span>
              </div>
            )}

            {/* Waiting for approval banner */}
            {emergencyStatus === 'waiting' && (
              <div style={{ marginBottom: '1.5rem', padding: '0.75rem', background: 'rgba(96,212,251,0.06)', borderLeft: '2px solid rgba(96,212,251,0.4)', display: 'flex', alignItems: 'center', gap: '0.5rem', animation: 'pulse-anim 2s infinite' }}>
                <span className="material-symbols-outlined" style={{ color: '#60d4fb', fontSize: '16px' }}>hourglass_top</span>
                <div>
                  <span style={{ fontSize: '0.6875rem', color: '#60d4fb', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.08em', display: 'block' }}>
                    Waiting for admin approval…
                  </span>
                  <span style={{ fontSize: '0.625rem', color: '#8f909e', letterSpacing: '0.05em' }}>
                    Request ID: {requestId} — Email sent to admin
                  </span>
                </div>
              </div>
            )}

            {emergencyStatus === 'approved' && (
              <div style={{ marginBottom: '1.5rem', padding: '0.75rem', background: 'rgba(74,222,128,0.08)', borderLeft: '2px solid rgba(74,222,128,0.5)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <span className="material-symbols-outlined" style={{ color: '#4ade80', fontSize: '16px' }}>verified</span>
                <span style={{ fontSize: '0.6875rem', color: '#4ade80', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  Admin approved — logging you in…
                </span>
              </div>
            )}

            <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>

                {/* Operator ID */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                  <label style={{ fontSize: '0.625rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', color: `${accentColor}cc` }}>Operator ID</label>
                  <div style={{ position: 'relative' }}>
                    <span className="material-symbols-outlined" style={iconStyle}>badge</span>
                    <input type="text" value={operatorId} onChange={e => setOperatorId(e.target.value)} placeholder="OP-XXXX-GLOBAL" required style={inputStyle}
                      onFocus={e => e.target.style.borderBottomColor = accentColor}
                      onBlur={e => e.target.style.borderBottomColor = 'transparent'} />
                  </div>
                </div>

                {/* Auth Key / Recovery Cipher */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                  <label style={{ fontSize: '0.625rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', color: `${accentColor}cc` }}>
                    {isRecovery ? 'Emergency Recovery Cipher' : 'Authorization Key'}
                  </label>
                  <div style={{ position: 'relative' }}>
                    <span className="material-symbols-outlined" style={iconStyle}>{isRecovery ? 'key_off' : 'vpn_key'}</span>
                    <input type="password" value={authKey} onChange={e => setAuthKey(e.target.value)}
                      placeholder={isRecovery ? 'Enter emergency cipher…' : '••••••••••••'} required style={inputStyle}
                      onFocus={e => e.target.style.borderBottomColor = accentColor}
                      onBlur={e => e.target.style.borderBottomColor = 'transparent'} />
                  </div>
                </div>
              </div>

              {/* Remember + Forgot/Back toggle */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: 'pointer' }}>
                  <input type="checkbox" checked={remember} onChange={e => setRemember(e.target.checked)} style={{ width: 16, height: 16, accentColor: '#60d4fb', borderRadius: 0 }} />
                  <span style={{ fontSize: '0.625rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: '#8f909e' }}>Remember Session</span>
                </label>
                {!isRecovery ? (
                  <button type="button" onClick={() => { setView(VIEWS.RECOVER); setError(''); setAuthKey(''); }}
                    style={{ background: 'none', border: 'none', cursor: 'pointer', fontSize: '0.625rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'rgba(96,212,251,0.6)' }}>
                    Forgot Cipher?
                  </button>
                ) : (
                  <button type="button" onClick={() => { setView(VIEWS.LOGIN); setError(''); setAuthKey(''); }}
                    style={{ background: 'none', border: 'none', cursor: 'pointer', fontSize: '0.625rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'rgba(197,197,212,0.5)' }}>
                    ← Back to Login
                  </button>
                )}
              </div>

              {/* Error */}
              {error && (
                <div style={{ padding: '0.5rem 0.75rem', background: 'rgba(255,180,171,0.1)', borderLeft: '2px solid #ffb4ab', color: '#ffb4ab', fontSize: '0.6875rem', fontWeight: 700, letterSpacing: '0.05em' }}>
                  {error}
                </div>
              )}

              {/* Submit */}
              <button type="submit" style={{
                width: '100%', padding: '1rem',
                background: isRecovery ? 'linear-gradient(135deg,#edb1ff,#8437a3)' : 'linear-gradient(135deg,#60d4fb,#00637a)',
                color: isRecovery ? '#320046' : '#003543',
                fontFamily: "'Inter', sans-serif", fontWeight: 800, fontSize: '0.8125rem',
                textTransform: 'uppercase', letterSpacing: '0.15em',
                border: 'none', borderRadius: '0.125rem', cursor: 'pointer',
                boxShadow: isRecovery ? '0 4px 20px 0 rgba(237,177,255,0.2)' : '0 4px 20px 0 rgba(96,212,251,0.2)',
                transition: 'filter 0.2s, transform 0.1s',
              }}
                onMouseEnter={e => e.currentTarget.style.filter = 'brightness(1.1)'}
                onMouseLeave={e => e.currentTarget.style.filter = 'brightness(1)'}
                onMouseDown={e => e.currentTarget.style.transform = 'scale(0.98)'}
                onMouseUp={e => e.currentTarget.style.transform = 'scale(1)'}
              >
                {submitting ? 'Checking backend role...' : isRecovery ? 'Verify Recovery Cipher' : 'Initialize Terminal'}
              </button>
              {!isRecovery && (
                <>
                  <button type="button" onClick={handleGuestAccess} disabled={submitting} style={{
                    width: '100%', padding: '0.95rem',
                    background: 'linear-gradient(135deg, rgba(34,197,94,0.22), rgba(45,212,191,0.16))',
                    color: '#d7fff0',
                    fontFamily: "'Inter', sans-serif", fontWeight: 800, fontSize: '0.78rem',
                    textTransform: 'uppercase', letterSpacing: '0.14em',
                    border: '1px solid rgba(45,212,191,0.45)', borderRadius: '0.125rem',
                    cursor: submitting ? 'default' : 'pointer',
                    opacity: submitting ? 0.72 : 1,
                  }}>
                    Join as Guest
                  </button>
                </>
              )}
              {import.meta.env.DEV && (
                <button type="button" onClick={handleLocalAccess} style={{
                  width: '100%', padding: '0.85rem',
                  background: '#1f2937',
                  color: '#dbeafe',
                  fontFamily: "'Inter', sans-serif", fontWeight: 800, fontSize: '0.75rem',
                  textTransform: 'uppercase', letterSpacing: '0.12em',
                  border: '1px solid rgba(147,197,253,0.35)', borderRadius: '0.125rem', cursor: 'pointer',
                }}>
                  Open Local Dashboard
                </button>
              )}
            </form>

            {/* Emergency — only in normal login view */}
            {view === VIEWS.LOGIN && (
              <div style={{ marginTop: '1rem', paddingTop: '1rem', borderTop: '1px solid rgba(69,70,82,0.15)', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.75rem' }}>
                <p style={{ fontSize: '0.625rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: '#8f909e', margin: 0 }}>
                  Administrative Overrides Only
                </p>
                <button type="button" onClick={handleEmergency}
                  disabled={emergencyStatus !== 'idle'}
                  style={{
                    display: 'flex', alignItems: 'center', gap: '0.5rem',
                    background: 'none', border: 'none',
                    cursor: emergencyStatus === 'idle' ? 'pointer' : 'default',
                    color: emergencyMeta.color, fontSize: '0.6875rem', fontWeight: 700,
                    textTransform: 'uppercase', letterSpacing: '0.1em', padding: '0.5rem 1rem',
                    transition: 'background 0.2s, color 0.3s',
                    animation: emergencyMeta.pulse ? 'pulse-anim 1.5s infinite' : 'none',
                  }}
                  onMouseEnter={e => { if (emergencyStatus === 'idle') e.currentTarget.style.background = 'rgba(255,180,171,0.1)'; }}
                  onMouseLeave={e => e.currentTarget.style.background = 'none'}
                >
                  <span className="material-symbols-outlined" style={{ fontSize: '16px' }}>{emergencyMeta.icon}</span>
                  {emergencyMeta.label}
                </button>
              </div>
            )}
          </div>

          {/* Metric blocks */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '0.25rem' }}>
            {[
              { label: 'Grid Load', value: '42.8%',   accent: '#60d4fb' },
              { label: 'Enc Level', value: 'AES-512', accent: '#edb1ff' },
              { label: 'Latency',   value: '12ms',     accent: '#8ccdff' },
            ].map(m => (
              <div key={m.label} style={{ background: '#1a1c1f', padding: '1rem', display: 'flex', flexDirection: 'column' }}>
                <span style={{ fontSize: '0.5625rem', textTransform: 'uppercase', letterSpacing: '0.2em', color: '#8f909e', marginBottom: '0.25rem' }}>{m.label}</span>
                <span style={{ fontFamily: "'Inter',sans-serif", fontSize: '1rem', fontWeight: 800 }}>{m.value}</span>
                <div style={{ width: '100%', height: 2, background: m.accent, marginTop: '0.5rem' }} />
              </div>
            ))}
          </div>
        </div>
        <LoginRobotHero />
      </main>

      <footer style={{ position: 'relative', zIndex: 10, width: '100%', padding: '0.75rem 1rem', borderTop: '1px solid rgba(69,70,82,0.1)', background: 'rgba(26,28,31,0.7)', backdropFilter: 'blur(20px)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '1rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <div style={{ width: 6, height: 6, borderRadius: '50%', background: '#60d4fb', animation: 'pulse-anim 2s infinite' }} />
          <span style={{ fontSize: '0.625rem', textTransform: 'uppercase', fontWeight: 700, letterSpacing: '0.1em', color: 'rgba(96,212,251,0.7)' }}>GEAS CORE NOMINAL</span>
        </div>
        <span style={{ fontSize: '0.5625rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: 'rgba(69,70,82,0.7)' }}>© 2026 GEAS GRID OPERATIONS</span>
      </footer>
    </div>
  );
};

export default LoginPage;
