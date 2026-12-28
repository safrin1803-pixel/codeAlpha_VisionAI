import React, { useEffect, useState } from 'react';
import Sidebar from './components/Sidebar';
import NotificationToast from './components/NotificationToast';
import OverviewDashboard from './pages/OverviewDashboard';
import LiveDetection from './pages/LiveDetection';
import VideoAnalysis from './pages/VideoAnalysis';
import ObjectTracking from './pages/ObjectTracking';
import ObjectCounting from './pages/ObjectCounting';
import CustomTraining from './pages/CustomTraining';
import ModelEvaluation from './pages/ModelEvaluation';
import DetectionAnalytics from './pages/DetectionAnalytics';
import DetectionHistory from './pages/DetectionHistory';
import SettingsPage from './pages/SettingsPage';
import { api } from './services/api';

export default function App() {
  const [activePage, setActivePage] = useState('overview');
  const [modelInfo, setModelInfo] = useState(null);
  const [webcamStatus, setWebcamStatus] = useState('stopped');
  const [toast, setToast] = useState(null);

  const notify = (message, type = 'success') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 4500);
  };

  const refreshSystem = async () => {
    try {
      const [h, w] = await Promise.all([api.getHealth(), api.getWebcamStatus()]);
      setModelInfo(h.model);
      setWebcamStatus(w.status);
    } catch {
      // backend might be starting
    }
  };

  useEffect(() => {
    refreshSystem();
    const timer = setInterval(refreshSystem, 4000);
    return () => clearInterval(timer);
  }, []);

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return <OverviewDashboard onNavigate={setActivePage} notify={notify} />;
      case 'live':
        return <LiveDetection notify={notify} />;
      case 'video':
        return <VideoAnalysis notify={notify} />;
      case 'tracking':
        return <ObjectTracking notify={notify} />;
      case 'counting':
        return <ObjectCounting notify={notify} />;
      case 'training':
        return <CustomTraining notify={notify} onModelUpdated={refreshSystem} />;
      case 'evaluation':
        return <ModelEvaluation notify={notify} />;
      case 'analytics':
        return <DetectionAnalytics notify={notify} />;
      case 'history':
        return <DetectionHistory notify={notify} />;
      case 'settings':
        return <SettingsPage notify={notify} onModelUpdated={refreshSystem} />;
      default:
        return <OverviewDashboard onNavigate={setActivePage} notify={notify} />;
    }
  };

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      <Sidebar
        activePage={activePage}
        onSelect={setActivePage}
        modelInfo={modelInfo}
        webcamStatus={webcamStatus}
      />
      <main className="flex-1 p-6 lg:p-8 overflow-y-auto max-w-[1600px]">
        {renderPage()}
      </main>
      <NotificationToast toast={toast} onDismiss={() => setToast(null)} />
    </div>
  );
}
