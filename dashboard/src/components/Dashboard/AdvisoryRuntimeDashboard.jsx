import React from 'react';

import { useAuth } from '../../context/AuthContext';
import Layout from '../Layout/Layout';
import AdvisoryServiceCyclePanel from './AdvisoryServiceCyclePanel';

function AdvisoryRuntimeDashboard() {
  const { hasPermission } = useAuth();
  const healthState = {
    label: 'Advisory Service',
    accent: '#2dd4bf',
    depotName: 'Grid-EV runtime',
    scenarioId: 'External schedule intake',
    networkId: 'V3 physical grid context',
    bundleLabel: 'PF surrogate + OPF repair candidates',
    bundleMode: 'advisory',
  };

  return (
    <Layout activeTab="advisory-runtime" healthState={healthState}>
      <AdvisoryServiceCyclePanel canReadRaw={hasPermission('read:raw')} />
    </Layout>
  );
}

export default AdvisoryRuntimeDashboard;
