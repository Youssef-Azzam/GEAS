import React, { useState, useEffect, useCallback, Suspense, lazy, useMemo } from 'react';
import { AuthProvider, useAuth } from './context/AuthContext';
import LoginPage from './components/Layout/LoginPage';
import Layout from './components/Layout/Layout';
import FeederOverview from './components/Dashboard/FeederOverview';
import TimeSlider from './components/Controls/TimeSlider';
import { ToastContainer } from './components/Layout/Toast';
import { getActiveBundleInfo, loadAllInitialData, loadScenarioPayload } from './data/loadPhase1';
import FinalTwinExplorer from './components/FinalTwin/FinalTwinExplorer';
import Phase39RehearsalExplorer from './components/FinalTwin/Phase39RehearsalExplorer';
import AdvisoryRuntimeDashboard from './components/Dashboard/AdvisoryRuntimeDashboard';

// Lazy-loaded tabs — only fetched when the user navigates to them
const VerdictAnalysis = lazy(() => import('./components/Dashboard/VerdictAnalysis'));
const RepairSuggestions = lazy(() => import('./components/Dashboard/RepairSuggestions'));
const AuditMonitoring = lazy(() => import('./components/Dashboard/AuditMonitoring'));

// Shared fallback spinner for lazy-loaded tabs
const TabFallback = () => (
  <div className="flex items-center justify-center h-64">
    <div className="loading-spinner"></div>
    <p className="ml-3 text-on-surface-variant text-sm">Loading module...</p>
  </div>
);

// Error boundary for lazy-loaded tabs
class TabErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error("Tab error:", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex items-center justify-center h-96">
          <div className="text-center p-6">
            <p className="text-error font-bold mb-2">Error Loading Tab</p>
            <p className="text-on-surface-variant text-sm mb-4">{this.state.error?.message}</p>
            <p className="text-on-surface-variant text-xs">Check console for details</p>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

// Inner dashboard — only rendered after authentication
function Dashboard() {
  const bundleInfo = useMemo(() => getActiveBundleInfo(), []);

  // Data state
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [manifest, setManifest] = useState(null);
  const [nodes, setNodes] = useState([]);
  const [edges, setEdges] = useState([]);
  const [scenarios, setScenarios] = useState([]);
  const [demoScenarios, setDemoScenarios] = useState({});

  // Selection state
  const [selectedScenarioId, setSelectedScenarioId] = useState(null);
  const [selectedScenarioPayload, setSelectedScenarioPayload] = useState(null);
  const [selectedCluster, setSelectedCluster] = useState(null);

  // Tab navigation state
  const [activeTab, setActiveTab] = useState(() => {
    try {
      return new URLSearchParams(window.location.search).get('tab') || 'overview';
    } catch {
      return 'overview';
    }
  });

  // Time navigation state
  const [currentTimestep, setCurrentTimestep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);

  // Load initial data on mount
  useEffect(() => {
    async function loadData() {
      try {
        setLoading(true);
        const data = await loadAllInitialData();

        setManifest(data.manifest);
        setNodes(data.nodes);
        setEdges(data.edges);
        setScenarios(data.scenarios);
        setDemoScenarios(data.demoScenarios);

        // Auto-select first "near" scenario for demo, or first available
        const defaultScenario = data.demoScenarios.near
          || data.demoScenarios.safe
          || (data.scenarios[0]?.scenario_id);

        if (defaultScenario) {
          setSelectedScenarioId(defaultScenario);
        }

        setError(null);
      } catch (err) {
        console.error('Failed to load dashboard data:', err);
        setError(err.message);
      } finally {
        setLoading(false);
      }
    }

    loadData();
  }, []);

  // Load scenario payload when selection changes
  useEffect(() => {
    async function loadPayload() {
      if (!selectedScenarioId) {
        setSelectedScenarioPayload(null);
        return;
      }

      try {
        const payload = await loadScenarioPayload(selectedScenarioId);
        setSelectedScenarioPayload(payload);
        setCurrentTimestep(0); // Reset timestep when scenario changes
        setIsPlaying(false);
      } catch (err) {
        console.error('Failed to load scenario payload:', err);
        setSelectedScenarioPayload(null);
      }
    }

    loadPayload();
  }, [selectedScenarioId]);

  const handleScenarioChange = (scenarioId) => {
    setSelectedScenarioId(scenarioId);
    setSelectedCluster(null); // Clear cluster selection when scenario changes
  };

  const handleClusterSelect = (cluster) => {
    setSelectedCluster(cluster);
  };

  const handleTimestepChange = useCallback((step) => {
    setCurrentTimestep(typeof step === 'function' ? step : step);
  }, []);

  const handlePlayPause = useCallback(() => {
    setIsPlaying(prev => !prev);
  }, []);

  // Get time parameters from manifest
  const totalSteps = manifest?.horizon_steps || 96;
  const stepMinutes = manifest?.time_resolution_minutes || 15;
  const healthState = useMemo(() => {
    const tier = selectedScenarioPayload?.overall_tier;
    if (tier === 'violation') {
      return {
        label: 'Critical',
        accent: '#ef4444',
        depotName: selectedScenarioPayload?.depot_name,
        scenarioId: selectedScenarioId,
        networkId: selectedScenarioPayload?.simbench_network_id,
        bundleLabel: manifest?.version,
        bundleMode: bundleInfo.key,
      };
    }
    if (tier === 'near') {
      return {
        label: 'Stressed',
        accent: '#eab308',
        depotName: selectedScenarioPayload?.depot_name,
        scenarioId: selectedScenarioId,
        networkId: selectedScenarioPayload?.simbench_network_id,
        bundleLabel: manifest?.version,
        bundleMode: bundleInfo.key,
      };
    }
    return {
      label: selectedScenarioId ? 'Nominal' : 'Awaiting Scenario',
      accent: selectedScenarioId ? '#22c55e' : '#60d4fb',
      depotName: selectedScenarioPayload?.depot_name,
      scenarioId: selectedScenarioId,
      networkId: selectedScenarioPayload?.simbench_network_id,
      bundleLabel: manifest?.version,
      bundleMode: bundleInfo.key,
    };
  }, [selectedScenarioId, selectedScenarioPayload, manifest, bundleInfo.key]);

  // Loading state
  if (loading) {
    return (
      <Layout healthState={healthState}>
        <div className="loading-container">
          <div className="loading-spinner"></div>
          <p>Loading grid data...</p>
        </div>
      </Layout>
    );
  }

  // Error state
  if (error) {
    return (
      <Layout healthState={healthState}>
        <div className="error-container">
          <h2>Failed to load dashboard data</h2>
          <p>{error}</p>
          <p>Make sure you have exported the dashboard bundle and placed it in <code>public/data/phase1/dashboard_bundle/</code></p>
        </div>
      </Layout>
    );
  }

  return (
    <Layout activeTab={activeTab} onTabSelect={setActiveTab} healthState={healthState}>
      {activeTab === 'overview' && (
        <FeederOverview
          nodes={nodes}
          edges={edges}
          scenarios={scenarios}
          demoScenarios={demoScenarios}
          selectedScenarioId={selectedScenarioId}
          selectedScenarioPayload={selectedScenarioPayload}
          manifest={manifest}
          onScenarioChange={handleScenarioChange}
          onClusterSelect={handleClusterSelect}
          selectedCluster={selectedCluster}
          onCloseCluster={() => setSelectedCluster(null)}
          currentTimestep={currentTimestep}
        />
      )}
      
      {activeTab === 'analysis' && (
        <TabErrorBoundary>
          <Suspense fallback={<TabFallback />}>
            <VerdictAnalysis
              scenarios={scenarios}
              selectedScenarioId={selectedScenarioId}
              selectedScenarioPayload={selectedScenarioPayload}
              manifest={manifest}
              onScenarioChange={handleScenarioChange}
            />
          </Suspense>
        </TabErrorBoundary>
      )}
      {activeTab === 'repair' && (
        <TabErrorBoundary>
          <Suspense fallback={<TabFallback />}>
            <RepairSuggestions
              scenarios={scenarios}
              selectedScenarioId={selectedScenarioId}
              selectedScenarioPayload={selectedScenarioPayload}
              manifest={manifest}
              onScenarioChange={handleScenarioChange}
            />
          </Suspense>
        </TabErrorBoundary>
      )}
      {activeTab === 'audit' && (
        <TabErrorBoundary>
          <Suspense fallback={<TabFallback />}>
            <AuditMonitoring
              scenarios={scenarios}
              selectedScenarioId={selectedScenarioId}
              selectedScenarioPayload={selectedScenarioPayload}
              manifest={manifest}
              onScenarioChange={handleScenarioChange}
            />
          </Suspense>
        </TabErrorBoundary>
      )}

      {/* Time slider - positioned at bottom center */}
      {selectedScenarioPayload && activeTab === 'overview' && (
        <div style={{
          position: 'fixed',
          bottom: '20px',
          left: '50%',
          transform: 'translateX(-50%)',
          zIndex: 1001,
          width: 'min(600px, 80vw)',
        }}>
          <TimeSlider
            currentStep={currentTimestep}
            totalSteps={totalSteps}
            stepMinutes={stepMinutes}
            onChange={handleTimestepChange}
            isPlaying={isPlaying}
            onPlayPause={handlePlayPause}
          />
        </div>
      )}
      {/* Toast notification container */}
      <ToastContainer />
    </Layout>
  );
}

// Root app — gate behind auth
function App() {
  const { isAuthenticated } = useAuth();
  const normalizedPath = window.location.pathname.replace(/\/+$/, '') || '/';
  const defaultDashboard = import.meta.env.VITE_DEFAULT_DASHBOARD || '';
  const advisoryRuntimeDefault = defaultDashboard === 'advisory-runtime';
  const isLegacyDashboardRoute = normalizedPath === '/legacy-dashboard';
  const isPhase39RehearsalRoute = normalizedPath === '/phase39-rehearsal';
  const isAdvisoryRuntimeRoute = normalizedPath === '/advisory-runtime';
  const isHomeRoute = normalizedPath === '/';
  const isFinalTwinRoute = normalizedPath === '/final-twin';
  const isRetiredPhaseRoute = ['/front-phase2', '/front-phase3', '/front-phase35', '/front-phase4'].includes(normalizedPath);
  if (!isAuthenticated) return <LoginPage />;
  if (advisoryRuntimeDefault && (isHomeRoute || isAdvisoryRuntimeRoute)) return <AdvisoryRuntimeDashboard />;
  if (isAdvisoryRuntimeRoute) return <AdvisoryRuntimeDashboard />;
  if (isLegacyDashboardRoute || isPhase39RehearsalRoute) return <AdvisoryRuntimeDashboard />;
  if (isHomeRoute || isFinalTwinRoute || isRetiredPhaseRoute) return <FinalTwinExplorer />;
  if (advisoryRuntimeDefault) return <AdvisoryRuntimeDashboard />;
  return <FinalTwinExplorer />;
}

// Wrap everything in the AuthProvider
export default function Root() {
  return (
    <AuthProvider>
      <App />
    </AuthProvider>
  );
}
