const ROLE_VISIBILITY = {
  grid_operator: ['summary', 'electrical', 'ev', 'scenario', 'provenance'],
  ev_operator: ['summary', 'ev', 'scenario', 'advisory'],
  admin: ['summary', 'electrical', 'ev', 'scenario', 'provenance', 'advanced', 'raw'],
  researcher: ['summary', 'scenario', 'provenance'],
};

function finiteNumber(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function formatNumber(value, decimals = 1) {
  const parsed = finiteNumber(value);
  if (parsed === null) return 'n/a';
  return parsed.toLocaleString(undefined, {
    maximumFractionDigits: decimals,
    minimumFractionDigits: decimals > 0 ? 0 : 0,
  });
}

function formatWithUnit(value, unit, decimals = 1) {
  const formatted = formatNumber(value, decimals);
  return formatted === 'n/a' ? formatted : `${formatted}${unit ? ` ${unit}` : ''}`;
}

export const FIELD_REGISTRY = {
  secondary_area_id: {
    shortLabel: 'Area',
    fullLabel: 'Secondary area ID',
    group: 'provenance',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin', 'researcher'],
    defaultVisibility: true,
    copyFullValue: true,
    tooltip: 'Secondary-area identifier for the selected topology/scenario region.',
  },
  ukpn_region_id: {
    shortLabel: 'UKPN region',
    fullLabel: 'UKPN region ID',
    group: 'provenance',
    roleVisibility: ['grid_operator', 'admin', 'researcher'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  station_id: {
    shortLabel: 'Station',
    fullLabel: 'EV station ID',
    group: 'ev',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  asset_id: {
    shortLabel: 'Asset',
    fullLabel: 'Asset row ID',
    group: 'advanced',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: false,
    advancedVisibility: true,
    copyFullValue: true,
  },
  electrical_node_id: {
    shortLabel: 'Node',
    fullLabel: 'Electrical node ID',
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  synthetic_bus_id: {
    shortLabel: 'Bus',
    fullLabel: 'Synthetic bus ID',
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  asset_pcc_synthetic_bus_id: {
    shortLabel: 'PCC bus',
    fullLabel: 'Point-of-common-coupling bus',
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  feeder_synthetic_bus_id: {
    shortLabel: 'Feeder bus',
    fullLabel: 'Feeder synthetic bus ID',
    group: 'electrical',
    roleVisibility: ['grid_operator', 'admin'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  electrical_edge_id: {
    shortLabel: 'Edge',
    fullLabel: 'Electrical edge ID',
    group: 'electrical',
    roleVisibility: ['grid_operator', 'admin'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  synthetic_cable_id: {
    shortLabel: 'Cable',
    fullLabel: 'Synthetic cable ID',
    group: 'electrical',
    roleVisibility: ['grid_operator', 'admin'],
    defaultVisibility: true,
    copyFullValue: true,
  },
  p_ev_capacity_kw: {
    shortLabel: 'EV capacity',
    fullLabel: 'EV capacity',
    unit: 'kW',
    decimals: 1,
    group: 'ev',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
  },
  assigned_kw: {
    shortLabel: 'Assigned kW',
    fullLabel: 'Assigned EV power',
    unit: 'kW',
    decimals: 1,
    group: 'ev',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
  },
  p_base_kw: {
    shortLabel: 'Base load',
    fullLabel: 'Base active load',
    unit: 'kW',
    decimals: 1,
    group: 'scenario',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
    zeroSemantics: {
      public_ev_station: 'EV-only node; no premises base load modeled.',
    },
  },
  q_base_kvar: {
    shortLabel: 'Base Q',
    fullLabel: 'Base reactive load',
    unit: 'kvar',
    decimals: 1,
    group: 'scenario',
    roleVisibility: ['grid_operator', 'admin'],
    defaultVisibility: false,
    hideIfZero: true,
  },
  v_min_pu: {
    shortLabel: 'Min voltage',
    fullLabel: 'Minimum voltage',
    unit: 'p.u.',
    decimals: 4,
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
    warningIfMissing: true,
  },
  vm_pu: {
    shortLabel: 'Voltage',
    fullLabel: 'Voltage magnitude',
    unit: 'p.u.',
    decimals: 4,
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
  },
  max_line_loading_percent: {
    shortLabel: 'Line loading',
    fullLabel: 'Maximum line loading',
    unit: '%',
    decimals: 1,
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
  },
  max_trafo_loading_percent: {
    shortLabel: 'Transformer loading',
    fullLabel: 'Maximum transformer loading',
    unit: '%',
    decimals: 1,
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
  },
  max_loading_percent: {
    shortLabel: 'Max loading',
    fullLabel: 'Maximum loading',
    unit: '%',
    decimals: 1,
    group: 'electrical',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
  },
  session_ids_json: {
    shortLabel: 'Session IDs',
    fullLabel: 'Charging-session IDs',
    group: 'advanced',
    roleVisibility: ['admin'],
    defaultVisibility: false,
    advancedVisibility: true,
    rawVisibility: true,
  },
  placement_truth_status: {
    shortLabel: 'Placement truth',
    fullLabel: 'Placement truth status',
    group: 'provenance',
    roleVisibility: ['grid_operator', 'ev_operator', 'admin'],
    defaultVisibility: true,
  },
  route_truth_status: {
    shortLabel: 'Route truth',
    fullLabel: 'Route truth status',
    group: 'provenance',
    roleVisibility: ['grid_operator', 'admin'],
    defaultVisibility: false,
    advancedVisibility: true,
  },
  electrical_truth_status: {
    shortLabel: 'Electrical truth',
    fullLabel: 'Electrical truth status',
    group: 'provenance',
    roleVisibility: ['grid_operator', 'admin'],
    defaultVisibility: false,
    advancedVisibility: true,
  },
  connectors_json: {
    shortLabel: 'Connectors JSON',
    fullLabel: 'Raw connector JSON',
    group: 'raw',
    roleVisibility: ['admin'],
    defaultVisibility: false,
    advancedVisibility: false,
    rawVisibility: true,
  },
  raw_records: {
    shortLabel: 'Raw records',
    fullLabel: 'Raw/source records',
    group: 'raw',
    roleVisibility: ['admin'],
    defaultVisibility: false,
    rawVisibility: true,
  },
};

export function getFieldMeta(rawKey) {
  const key = String(rawKey || '').trim();
  return FIELD_REGISTRY[key] || FIELD_REGISTRY[key.toLowerCase()] || {
    shortLabel: key
      .replace(/^raw[_\s-]*/i, '')
      .replace(/^pf[_\s-]*/i, 'PF ')
      .replace(/_/g, ' ')
      .replace(/\s+/g, ' ')
      .trim() || 'Field',
    fullLabel: key || 'Field',
    group: 'advanced',
    roleVisibility: ['admin'],
    defaultVisibility: false,
    advancedVisibility: true,
  };
}

export function fieldLabelFor(rawKey, variant = 'short') {
  const meta = getFieldMeta(rawKey);
  return variant === 'full' ? (meta.fullLabel || meta.shortLabel) : (meta.shortLabel || meta.fullLabel || 'Field');
}

export function compactLabel(rawKey, max = 28) {
  const text = fieldLabelFor(rawKey, 'short');
  return text.length > max ? `${text.slice(0, max - 1).trim()}...` : text;
}

export function formatDisplayId(rawId, type = 'generic') {
  const text = String(rawId ?? '').trim();
  if (!text) return 'n/a';

  const lpnMatch = text.match(/^LPN-S0*(\d+)$/i);
  if (lpnMatch) return `LPN-${Number(lpnMatch[1])}`;

  const phaseRegionKeyMatch = text.match(/^phase3_9_secondary_area[_:]LPN-S0*(\d+)$/i);
  if (phaseRegionKeyMatch) return `LPN-${Number(phaseRegionKeyMatch[1])}`;

  const scenarioParts = text.split('::').filter(Boolean);
  if (scenarioParts.length >= 2) {
    const family = scenarioParts[scenarioParts.length - 1].replace(/_/g, ' ');
    const areaPart = scenarioParts.find((part) => /LPN[_-]S0*\d+/i.test(part));
    const areaMatch = areaPart?.match(/LPN[_-]S0*(\d+)/i);
    const area = areaMatch ? `LPN-${Number(areaMatch[1])}` : null;
    return area ? `${family} / ${area}` : family;
  }

  const batchMatch = text.match(/(bal48on\d+).*?(batch[_-]?\d+)/i);
  if (batchMatch) return `${batchMatch[1]} / ${batchMatch[2].replace('_', ' ')}`;

  const syntheticAreaMatch = text.match(/LPN-S0*(\d+)/i);
  if (syntheticAreaMatch && text.includes(':')) {
    const tokens = text.split(':').filter(Boolean);
    const last = tokens.slice(-2).join(':');
    const lastThree = tokens.slice(-3).join(':');
    const tail = lastThree.startsWith('edge:') ? lastThree : last;
    if (/(public_ev|service_terminal|load|edge|transformer|bus)/i.test(tail)) {
      return `${formatDisplayId(`LPN-S${syntheticAreaMatch[1]}`, 'area')} ${tail}`;
    }
  }

  const phaseAreaMatch = text.match(/(LPN-S0*\d+).*?(area_[^:|/]+)/i);
  if (phaseAreaMatch) return `${formatDisplayId(phaseAreaMatch[1], 'area')} / ${phaseAreaMatch[2]}`;

  if (type === 'station' && text.length > 18) return `${text.slice(0, 8)}...${text.slice(-6)}`;
  if (type === 'node' && text.length > 28) return `${text.slice(0, 14)}...${text.slice(-8)}`;
  if (type === 'scenario' && text.length > 34) return `${text.slice(0, 18)}...${text.slice(-10)}`;
  if (text.length > 40) return `${text.slice(0, 18)}...${text.slice(-10)}`;

  return text;
}

export function isFieldVisibleForRole(rawKey, role = 'grid_operator', options = {}) {
  const meta = getFieldMeta(rawKey);
  const roleGroups = ROLE_VISIBILITY[role] || ROLE_VISIBILITY.grid_operator;
  if (options.raw) return role === 'admin' && (meta.rawVisibility || meta.group === 'raw' || meta.group === 'advanced');
  if (options.advanced) return role === 'admin' || meta.advancedVisibility || roleGroups.includes(meta.group);
  if (meta.roleVisibility && !meta.roleVisibility.includes(role)) return false;
  if (!roleGroups.includes(meta.group)) return false;
  return meta.defaultVisibility !== false;
}

export function formatFieldValue(rawKey, value, context = {}) {
  const meta = getFieldMeta(rawKey);
  const parsed = finiteNumber(value);
  const isEmpty = value === null || value === undefined || value === '';
  const isZero = parsed !== null && Math.abs(parsed) < 1e-9;

  if (isEmpty && meta.hideIfEmpty !== false) {
    return {
      hidden: true,
      displayValue: 'n/a',
      warning: meta.warningIfMissing ? 'Value unavailable in the active payload.' : null,
    };
  }

  if (isZero && meta.hideIfZero) return { hidden: true, displayValue: '0' };

  let displayValue = String(value);
  if (meta.unit || parsed !== null) {
    displayValue = parsed === null ? String(value) : formatWithUnit(parsed, meta.unit, meta.decimals ?? 1);
  }

  const idType = rawKey.includes('station') ? 'station'
    : rawKey.includes('scenario') ? 'scenario'
    : rawKey.includes('node') || rawKey.includes('bus') ? 'node'
    : 'generic';
  const copyFullValue = Boolean(meta.copyFullValue);
  if (copyFullValue) displayValue = formatDisplayId(value, idType);

  const objectType = String(context.objectType || context.asset?.asset_type || '').toLowerCase();
  const zeroSemantic = isZero && meta.zeroSemantics
    ? meta.zeroSemantics[objectType] || (objectType.includes('public_ev') ? meta.zeroSemantics.public_ev_station : null)
    : null;

  return {
    hidden: false,
    displayValue,
    fullValue: String(value ?? ''),
    tooltip: meta.tooltip || meta.fullLabel,
    unit: meta.unit,
    copyFullValue,
    semanticChip: zeroSemantic || null,
    warning: isEmpty && meta.warningIfMissing ? 'Value unavailable in the active payload.' : null,
  };
}

export function roleCanSeeRaw(role) {
  return role === 'admin';
}
