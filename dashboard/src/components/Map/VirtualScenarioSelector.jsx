import React, { useState, useRef, useEffect, useMemo } from 'react';

/**
 * Virtual scrolling scenario selector for large scenario lists
 * Only renders visible items to handle 100k+ scenarios efficiently
 */
const VirtualScenarioSelector = ({
  scenarios,
  demoScenarios,
  selectedScenarioId,
  onScenarioChange
}) => {
  const [searchText, setSearchText] = useState('');
  const [isOpen, setIsOpen] = useState(false);
  const [visibleStart, setVisibleStart] = useState(0);
  const scrollContainerRef = useRef(null);

  const ITEM_HEIGHT = 32;
  const VISIBLE_ITEMS = 10;
  const CONTAINER_HEIGHT = ITEM_HEIGHT * VISIBLE_ITEMS;

  // Filter scenarios based on search
  const filteredScenarios = useMemo(() => {
    if (!searchText) return scenarios;
    const lower = searchText.toLowerCase();
    return scenarios.filter(s =>
      s.scenario_id?.toLowerCase().includes(lower) ||
      s.overall_tier?.toLowerCase().includes(lower)
    );
  }, [scenarios, searchText]);

  // Calculate visible range
  const visibleEnd = Math.min(visibleStart + VISIBLE_ITEMS, filteredScenarios.length);
  const visibleItems = filteredScenarios.slice(visibleStart, visibleEnd);

  // Handle scroll
  const handleScroll = (e) => {
    const scrollTop = e.target.scrollTop;
    const newStart = Math.floor(scrollTop / ITEM_HEIGHT);
    setVisibleStart(newStart);
  };

  // Get selected scenario display
  const selectedScenario = scenarios.find(s => s.scenario_id === selectedScenarioId);
  const displayText = selectedScenario
    ? `${selectedScenario.scenario_id} (${selectedScenario.overall_tier})`
    : 'Select scenario';

  return (
    <div style={{
      position: 'absolute',
      top: '10px',
      right: '10px',
      zIndex: 9999,
      pointerEvents: 'auto',
      background: 'rgba(15, 23, 42, 0.9)',
      padding: '12px',
      borderRadius: '8px',
      boxShadow: '0 4px 6px rgba(0, 0, 0, 0.3)',
      minWidth: '220px',
      maxWidth: '280px',
    }}>
      <label style={{
        color: '#94a3b8',
        fontSize: '12px',
        display: 'block',
        marginBottom: '6px',
        fontWeight: '500'
      }}>
        Scenario ({filteredScenarios.length})
      </label>

      {/* Main selector button */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        style={{
          width: '100%',
          padding: '8px',
          background: '#1e293b',
          color: '#f1f5f9',
          border: '1px solid #334155',
          borderRadius: '4px',
          fontSize: '13px',
          cursor: 'pointer',
          textAlign: 'left',
          overflow: 'hidden',
          textOverflow: 'ellipsis',
          whiteSpace: 'nowrap',
        }}
      >
        {displayText} ▼
      </button>

      {/* Search box */}
      {isOpen && (
        <input
          type="text"
          placeholder="Search scenarios..."
          value={searchText}
          onChange={(e) => {
            setSearchText(e.target.value);
            setVisibleStart(0);
          }}
          style={{
            width: '100%',
            padding: '6px 8px',
            marginTop: '8px',
            marginBottom: '6px',
            background: '#0f172a',
            color: '#f1f5f9',
            border: '1px solid #334155',
            borderRadius: '4px',
            fontSize: '12px',
            boxSizing: 'border-box',
          }}
          onClick={(e) => e.stopPropagation()}
        />
      )}

      {/* Virtual scroll container */}
      {isOpen && (
        <>
          <div
            ref={scrollContainerRef}
            onScroll={handleScroll}
            style={{
              height: `${CONTAINER_HEIGHT}px`,
              overflowY: 'auto',
              background: '#0f172a',
              border: '1px solid #334155',
              borderRadius: '4px',
              marginBottom: '8px',
              position: 'relative',
            }}
          >
            {/* Spacer for scrolled-out items */}
            <div style={{ height: `${visibleStart * ITEM_HEIGHT}px` }} />

            {/* Visible items */}
            {visibleItems.map((scenario, idx) => (
              <div
                key={scenario.scenario_id}
                onClick={() => {
                  onScenarioChange(scenario.scenario_id);
                  setIsOpen(false);
                  setSearchText('');
                }}
                style={{
                  padding: '6px 8px',
                  height: `${ITEM_HEIGHT}px`,
                  lineHeight: `${ITEM_HEIGHT}px`,
                  background: selectedScenarioId === scenario.scenario_id
                    ? '#1e293b'
                    : 'transparent',
                  color: '#f1f5f9',
                  cursor: 'pointer',
                  fontSize: '12px',
                  borderLeft: selectedScenarioId === scenario.scenario_id
                    ? '3px solid #3b82f6'
                    : '3px solid transparent',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                  transition: 'background 0.1s',
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.background = '#1e293b';
                }}
                onMouseLeave={(e) => {
                  if (selectedScenarioId !== scenario.scenario_id) {
                    e.currentTarget.style.background = 'transparent';
                  }
                }}
              >
                {scenario.scenario_id} <span style={{ color: '#94a3b8' }}>({scenario.overall_tier})</span>
              </div>
            ))}

            {/* Spacer for scrolled-in items below */}
            <div style={{ height: `${Math.max(0, (filteredScenarios.length - visibleEnd) * ITEM_HEIGHT)}px` }} />
          </div>

          {/* Demo quick-select buttons */}
          <div style={{ display: 'flex', gap: '4px' }}>
            {demoScenarios.safe && (
              <button
                onClick={() => {
                  onScenarioChange(demoScenarios.safe);
                  setIsOpen(false);
                  setSearchText('');
                }}
                style={{
                  flex: 1,
                  padding: '4px 8px',
                  background: '#22c55e',
                  color: 'white',
                  border: 'none',
                  borderRadius: '4px',
                  fontSize: '11px',
                  cursor: 'pointer',
                }}
              >
                Safe
              </button>
            )}
            {demoScenarios.near && (
              <button
                onClick={() => {
                  onScenarioChange(demoScenarios.near);
                  setIsOpen(false);
                  setSearchText('');
                }}
                style={{
                  flex: 1,
                  padding: '4px 8px',
                  background: '#eab308',
                  color: 'black',
                  border: 'none',
                  borderRadius: '4px',
                  fontSize: '11px',
                  cursor: 'pointer',
                }}
              >
                Near
              </button>
            )}
            {demoScenarios.violation && (
              <button
                onClick={() => {
                  onScenarioChange(demoScenarios.violation);
                  setIsOpen(false);
                  setSearchText('');
                }}
                style={{
                  flex: 1,
                  padding: '4px 8px',
                  background: '#ef4444',
                  color: 'white',
                  border: 'none',
                  borderRadius: '4px',
                  fontSize: '11px',
                  cursor: 'pointer',
                }}
              >
                Violation
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
};

export default VirtualScenarioSelector;
