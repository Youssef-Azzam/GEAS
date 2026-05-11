import { statusChipMeta, statusPalette } from './dataTruth';

export default function DataSourceChip({ kind = 'missing', label, detail }) {
  const meta = statusChipMeta(kind);
  const palette = statusPalette(meta.status);
  return (
    <span
      className="inline-flex max-w-full min-w-0 items-center justify-center rounded-full border px-2.5 py-1 text-center text-[9px] font-black uppercase leading-tight tracking-[0.1em] [overflow-wrap:anywhere] sm:whitespace-nowrap"
      style={{ borderColor: `${palette.border}66`, backgroundColor: palette.bg, color: palette.text }}
      title={detail || meta.detail}
    >
      {label || meta.label}
    </span>
  );
}
