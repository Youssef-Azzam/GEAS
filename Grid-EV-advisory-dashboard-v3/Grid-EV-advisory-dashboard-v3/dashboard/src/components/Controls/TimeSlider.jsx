import React, { useEffect, useRef } from 'react';

/**
 * Time slider for navigating through simulation timesteps.
 * Shows time in HH:MM format based on step * resolution.
 */
const TimeSlider = ({
    currentStep = 0,
    totalSteps = 96,
    stepMinutes = 15,
    onChange,
    isPlaying = false,
    onPlayPause,
}) => {
    const intervalRef = useRef(null);

    // Format step to time string
    const formatTime = (step) => {
        const totalMinutes = step * stepMinutes;
        const hours = Math.floor(totalMinutes / 60) % 24;
        const minutes = totalMinutes % 60;
        return `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}`;
    };

    // Auto-play logic
    useEffect(() => {
        if (isPlaying) {
            intervalRef.current = setInterval(() => {
                onChange((prev) => (prev + 1) % totalSteps);
            }, 500); // 500ms per step
        } else {
            clearInterval(intervalRef.current);
        }

        return () => clearInterval(intervalRef.current);
    }, [isPlaying, totalSteps, onChange]);

    return (
        <div className="time-slider" style={{
            display: 'flex',
            alignItems: 'center',
            gap: '12px',
            padding: '12px 16px',
            background: 'rgba(15, 23, 42, 0.95)',
            borderRadius: '8px',
            boxShadow: '0 4px 6px rgba(0, 0, 0, 0.3)',
        }}>
            {/* Play/Pause button */}
            <button
                onClick={onPlayPause}
                style={{
                    width: '36px',
                    height: '36px',
                    borderRadius: '50%',
                    background: isPlaying ? '#ef4444' : '#22c55e',
                    color: 'white',
                    border: 'none',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontSize: '16px',
                }}
                title={isPlaying ? 'Pause' : 'Play'}
            >
                {isPlaying ? '⏸' : '▶'}
            </button>

            {/* Time display */}
            <div style={{
                minWidth: '50px',
                textAlign: 'center',
                fontFamily: 'monospace',
                fontSize: '14px',
                fontWeight: 'bold',
                color: '#f1f5f9',
            }}>
                {formatTime(currentStep)}
            </div>

            {/* Slider */}
            <input
                type="range"
                min={0}
                max={totalSteps - 1}
                value={currentStep}
                onChange={(e) => onChange(parseInt(e.target.value, 10))}
                style={{
                    flex: 1,
                    height: '6px',
                    cursor: 'pointer',
                    accentColor: '#3b82f6',
                }}
            />

            {/* Step indicator */}
            <div style={{
                fontSize: '11px',
                color: '#94a3b8',
                minWidth: '60px',
                textAlign: 'right',
            }}>
                Step {currentStep + 1}/{totalSteps}
            </div>
        </div>
    );
};

export default TimeSlider;
