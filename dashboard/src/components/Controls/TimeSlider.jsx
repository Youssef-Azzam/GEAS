import React, { useEffect, useRef, useState } from 'react';

const TimeSlider = ({
    currentStep = 0,
    totalSteps = 96,
    stepMinutes = 15,
    onChange,
    isPlaying = false,
    onPlayPause,
}) => {
    const intervalRef = useRef(null);
    const [isCollapsed, setIsCollapsed] = useState(true);

    const formatTime = (step) => {
        const totalMinutes = step * stepMinutes;
        const hours = Math.floor(totalMinutes / 60) % 24;
        const minutes = totalMinutes % 60;
        return `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}`;
    };

    useEffect(() => {
        if (isPlaying) {
            intervalRef.current = setInterval(() => {
                onChange((prev) => (prev + 1) % totalSteps);
            }, 500);
        } else {
            clearInterval(intervalRef.current);
        }
        return () => clearInterval(intervalRef.current);
    }, [isPlaying, totalSteps, onChange]);

    if (isCollapsed) {
        return (
            <div 
                className="bg-surface-container-highest/90 backdrop-blur-[24px] px-6 py-2 rounded-t-lg cursor-pointer flex items-center justify-between gap-4 shadow-[0_-4px_48px_rgba(176,198,255,0.06)] transition-all hover:bg-surface-container-highest border-t border-x border-outline-variant/15"
                onClick={() => setIsCollapsed(false)}
            >
                <div className="flex items-center gap-3">
                    <div className={`w-1.5 h-1.5 rounded-full ${isPlaying ? 'bg-secondary animate-pulse' : 'bg-surface-container-lowest'}`}></div>
                    <span className="font-label text-xs text-secondary font-bold tracking-widest">{formatTime(currentStep)}</span>
                </div>
                <div className="w-8 h-1 bg-on-surface-variant/30 rounded-full mx-auto" />
                <span className="font-label text-[9px] text-on-surface-variant tracking-widest uppercase">Timeline</span>
            </div>
        );
    }

    return (
        <div className="bg-surface-container-highest/90 backdrop-blur-[24px] p-4 rounded-t-lg flex flex-col gap-3 border-t border-x border-outline-variant/15 shadow-[0_-4px_48px_rgba(176,198,255,0.06)] relative h-[80px]">
            {/* Collapse Handle */}
            <div 
                className="w-12 h-1 bg-on-surface-variant/30 rounded-full mx-auto hover:bg-on-surface-variant/60 cursor-pointer absolute top-2 left-1/2 -translate-x-1/2 transition-colors"
                onClick={() => setIsCollapsed(true)}
            />
            
            <div className="flex items-center gap-6 mt-2">
                {/* Play Action (Primary Gradient) */}
                <button
                    onClick={onPlayPause}
                    className="w-8 h-8 rounded bg-gradient-to-br from-primary to-primary-container flex items-center justify-center transition-all hover:brightness-110 active:scale-95 shadow-md"
                    title={isPlaying ? 'Pause' : 'Play'}
                >
                    <span className="material-symbols-outlined text-surface-container-lowest text-lg font-bold">
                        {isPlaying ? 'pause' : 'play_arrow'}
                    </span>
                </button>

                {/* Time Display */}
                <div className="font-label text-lg font-black text-on-surface w-14 text-center tracking-tighter">
                    {formatTime(currentStep)}
                </div>

                {/* Slider bar */}
                <div className="flex-1 relative group h-8 flex items-center cursor-pointer">
                    <input
                        type="range"
                        min={0}
                        max={totalSteps - 1}
                        value={currentStep}
                        onChange={(e) => onChange(parseInt(e.target.value, 10))}
                        className="w-full absolute z-10 opacity-0 cursor-pointer h-full"
                    />
                    {/* Visual Track */}
                    <div className="w-full h-1 bg-surface-container-lowest rounded-full overflow-hidden absolute pointer-events-none">
                        <div 
                           className="h-full bg-secondary"
                           style={{ width: `${(currentStep / (totalSteps - 1)) * 100}%` }}
                        />
                    </div>
                </div>

                {/* Step info */}
                <div className="font-label text-xs text-on-surface-variant uppercase w-24 text-right tracking-widest">
                    Step <span className="text-on-surface font-bold">{currentStep + 1}</span>/{totalSteps}
                </div>
            </div>
        </div>
    );
};

export default TimeSlider;
