import React from 'react';
import {
    LineChart,
    Line,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ReferenceLine,
    ResponsiveContainer,
    Legend,
} from 'recharts';

/**
 * Time series chart for displaying scenario metrics over time.
 * Shows voltage, loading, or stress traces with threshold lines.
 */
const TimeSeriesChart = ({
    data = [],           // Array of {t: timestep, value: number}
    title = 'Time Series',
    yLabel = 'Value',
    yDomain = [0.9, 1.1],
    thresholds = [],     // Array of {value: number, color: string, label: string}
    color = '#3b82f6',
    height = 200,
    currentStep = null,  // Highlight current timestep if provided
    stepMinutes = 15,
}) => {
    // Format timestep to time
    const formatTime = (step) => {
        const totalMinutes = step * stepMinutes;
        const hours = Math.floor(totalMinutes / 60) % 24;
        return `${hours}:00`;
    };

    // Custom tooltip
    const CustomTooltip = ({ active, payload, label }) => {
        if (active && payload && payload.length) {
            const totalMinutes = label * stepMinutes;
            const hours = Math.floor(totalMinutes / 60) % 24;
            const minutes = totalMinutes % 60;
            const timeStr = `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}`;

            return (
                <div style={{
                    background: 'rgba(15, 23, 42, 0.95)',
                    padding: '8px 12px',
                    borderRadius: '4px',
                    border: '1px solid #334155',
                    color: '#f1f5f9',
                    fontSize: '12px',
                }}>
                    <div style={{ fontWeight: 'bold', marginBottom: '4px' }}>{timeStr}</div>
                    <div>{yLabel}: {payload[0].value.toFixed(4)}</div>
                </div>
            );
        }
        return null;
    };

    return (
        <div style={{ marginBottom: '16px' }}>
            <div style={{
                fontSize: '12px',
                fontWeight: 'bold',
                color: '#e2e8f0',
                marginBottom: '8px',
            }}>
                {title}
            </div>
            <ResponsiveContainer width="100%" height={height}>
                <LineChart data={data} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis
                        dataKey="t"
                        tickFormatter={formatTime}
                        stroke="#64748b"
                        fontSize={10}
                        tickCount={6}
                    />
                    <YAxis
                        domain={yDomain}
                        stroke="#64748b"
                        fontSize={10}
                        width={40}
                    />
                    <Tooltip content={<CustomTooltip />} />

                    {/* Threshold lines */}
                    {thresholds.map((th, i) => (
                        <ReferenceLine
                            key={i}
                            y={th.value}
                            stroke={th.color}
                            strokeDasharray="5 5"
                            strokeWidth={1}
                            label={{
                                value: th.label,
                                fill: th.color,
                                fontSize: 9,
                                position: 'right',
                            }}
                        />
                    ))}

                    {/* Current timestep indicator */}
                    {currentStep !== null && (
                        <ReferenceLine
                            x={currentStep}
                            stroke="#f59e0b"
                            strokeWidth={2}
                            label={{
                                value: '▼',
                                fill: '#f59e0b',
                                position: 'top',
                            }}
                        />
                    )}

                    {/* Main data line */}
                    <Line
                        type="monotone"
                        dataKey="value"
                        stroke={color}
                        strokeWidth={2}
                        dot={false}
                        activeDot={{ r: 4, stroke: color, strokeWidth: 2, fill: '#fff' }}
                    />
                </LineChart>
            </ResponsiveContainer>
        </div>
    );
};

/**
 * Stress chart with built-in thresholds for voltage visualization.
 */
export const VoltageChart = ({ timeseries, currentStep, stepMinutes = 15 }) => {
    if (!timeseries?.v_min) return null;

    const data = timeseries.v_min.map((v, i) => ({ t: i, value: v }));

    return (
        <TimeSeriesChart
            data={data}
            title="Minimum Voltage (p.u.)"
            yLabel="V_min"
            yDomain={[0.9, 1.05]}
            color="#22c55e"
            currentStep={currentStep}
            stepMinutes={stepMinutes}
            thresholds={[
                { value: 0.97, color: '#eab308', label: 'Near' },
                { value: 0.95, color: '#ef4444', label: 'Limit' },
            ]}
        />
    );
};

/**
 * Loading chart for line/trafo loading visualization.
 */
export const LoadingChart = ({ timeseries, currentStep, stepMinutes = 15 }) => {
    if (!timeseries?.line_loading_max && !timeseries?.trafo_loading_max) return null;

    // Use max of line and trafo loading
    const lineData = timeseries.line_loading_max || [];
    const trafoData = timeseries.trafo_loading_max || [];
    const maxLen = Math.max(lineData.length, trafoData.length);

    const data = Array.from({ length: maxLen }, (_, i) => ({
        t: i,
        value: Math.max(lineData[i] || 0, trafoData[i] || 0),
    }));

    return (
        <TimeSeriesChart
            data={data}
            title="Max Loading (%)"
            yLabel="Loading"
            yDomain={[0, 150]}
            color="#f97316"
            currentStep={currentStep}
            stepMinutes={stepMinutes}
            thresholds={[
                { value: 90, color: '#eab308', label: 'Near' },
                { value: 100, color: '#ef4444', label: 'Limit' },
            ]}
        />
    );
};

/**
 * Stress score chart.
 */
export const StressChart = ({ timeseries, currentStep, stepMinutes = 15 }) => {
    if (!timeseries?.stress) return null;

    const data = timeseries.stress.map((s, i) => ({ t: i, value: s }));

    return (
        <TimeSeriesChart
            data={data}
            title="Stress Score"
            yLabel="Stress"
            yDomain={[0, Math.max(10, ...timeseries.stress) * 1.1]}
            color="#ef4444"
            currentStep={currentStep}
            stepMinutes={stepMinutes}
            thresholds={[
                { value: 2, color: '#eab308', label: 'Caution' },
                { value: 5, color: '#ef4444', label: 'Critical' },
            ]}
        />
    );
};

export default TimeSeriesChart;
