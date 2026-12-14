import React, { useCallback } from 'react';

function hexToRgb(hex) {
  const normalized = String(hex || '').replace('#', '').trim();
  if (!/^[0-9a-f]{6}$/i.test(normalized)) return '189, 244, 255';
  const value = Number.parseInt(normalized, 16);
  return `${(value >> 16) & 255}, ${(value >> 8) & 255}, ${value & 255}`;
}

export default function SpotlightCard({
  as = 'div',
  accent = '#bdf4ff',
  className = '',
  style,
  onPointerMove,
  children,
  ...props
}) {
  const handlePointerMove = useCallback((event) => {
    const rect = event.currentTarget.getBoundingClientRect();
    event.currentTarget.style.setProperty('--ft-spotlight-x', `${event.clientX - rect.left}px`);
    event.currentTarget.style.setProperty('--ft-spotlight-y', `${event.clientY - rect.top}px`);
    onPointerMove?.(event);
  }, [onPointerMove]);

  return React.createElement(as, {
    className: `ft-spotlight-card ${className}`,
    style: { '--ft-spotlight-rgb': hexToRgb(accent), ...style },
    onPointerMove: handlePointerMove,
    ...props,
  }, children);
}
