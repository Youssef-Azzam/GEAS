export const GENERAL_OBJECT_TABS = [
  ['summary', 'Summary'],
  ['charts', 'Charts'],
  ['metrics', 'Metrics'],
  ['network', 'Network'],
  ['provenance', 'Provenance'],
  ['advanced', 'Advanced'],
];

export const EV_STATION_TABS = [
  ['summary', 'Summary'],
  ['charts', 'Charts'],
  ['metrics', 'Metrics'],
  ['sessions', 'Sessions'],
  ['advisory', 'Advisory'],
  ['network', 'Network Placement'],
  ['advanced', 'Advanced'],
];

export default function DetailTabs({ active, onChange, tabs = GENERAL_OBJECT_TABS }) {
  return (
    <div className="mt-5 grid grid-cols-2 gap-1 rounded-2xl border border-[#424655]/40 bg-[#101722] p-1 sm:grid-cols-3 lg:flex lg:flex-wrap lg:overflow-hidden">
      {tabs.map(([key, label]) => (
        <button
          key={key}
          type="button"
          onClick={() => onChange(key)}
          className={`min-h-11 min-w-0 cursor-pointer rounded-xl px-2 py-2 text-[11px] font-black uppercase leading-tight tracking-[0.08em] transition-colors duration-200 motion-reduce:transition-none lg:flex-1 lg:basis-[136px] lg:px-3 lg:text-xs ${
            active === key ? 'bg-[#1d2430] text-[#60a5fa] shadow-[0_8px_22px_rgba(0,0,0,0.22)]' : 'text-[#93a3bd] hover:bg-[#151a22] hover:text-[#dfe2eb]'
          }`}
          aria-pressed={active === key}
        >
          {label}
        </button>
      ))}
    </div>
  );
}
