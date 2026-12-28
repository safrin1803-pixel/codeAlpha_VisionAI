import React, { useEffect, useState } from 'react';
import { Activity, Users, Car, Crosshair, Video, Cpu, RefreshCw } from 'lucide-react';
import MetricCard from '../components/MetricCard';
import { ClassDistributionChart, SessionPerformanceChart } from '../charts/Charts';
import { api } from '../services/api';

export default function OverviewDashboard({ onNavigate, notify }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    try {
      const res = await api.getOverview();
      setData(res);
    } catch (err) {
      notify(err.message, 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, []);

  if (loading && !data) {
    return <div className="p-8 text-slate-400">Loading dashboard metrics...</div>;
  }

  const counts = data?.counts || {};
  const classChartData = [
    { name: 'Person', count: counts.person_count || 0 },
    { name: 'Car', count: counts.car_count || 0 },
    { name: 'Motorcycle', count: counts.motorcycle_count || 0 },
    { name: 'Bus', count: counts.bus_count || 0 },
    { name: 'Truck', count: counts.truck_count || 0 },
    { name: 'Bicycle', count: counts.bicycle_count || 0 },
  ];

  const live = data?.webcam || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Overview Dashboard</h2>
          <p className="text-sm text-slate-400">
            Real-time telemetry from YOLO11 inference, ByteTrack trajectories, and SQLite analytics
          </p>
        </div>
        <button
          onClick={load}
          className="flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-sm text-slate-200 border border-slate-700 cursor-pointer"
        >
          <RefreshCw className="w-4 h-4" /> Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Total Detections"
          value={(data?.total_detections || 0).toLocaleString()}
          subtitle={`${data?.sessions_count || 0} recorded sessions`}
          icon={Activity}
          accent="cyan"
        />
        <MetricCard
          title="Unique Tracked Objects"
          value={(data?.unique_tracks || 0).toLocaleString()}
          subtitle={`${live.active_tracks || 0} active in live stream`}
          icon={Crosshair}
          accent="emerald"
        />
        <MetricCard
          title="Pedestrians Counted"
          value={(counts.person_count || 0).toLocaleString()}
          subtitle="Unique Person IDs"
          icon={Users}
          accent="blue"
        />
        <MetricCard
          title="Vehicles Counted"
          value={(counts.vehicle_count || 0).toLocaleString()}
          subtitle={`${counts.line_crossings || 0} virtual line crossings`}
          icon={Car}
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {[
          { label: 'Cars', val: counts.car_count || 0, color: 'text-blue-400' },
          { label: 'Motorcycles', val: counts.motorcycle_count || 0, color: 'text-pink-400' },
          { label: 'Buses', val: counts.bus_count || 0, color: 'text-amber-400' },
          { label: 'Trucks', val: counts.truck_count || 0, color: 'text-violet-400' },
          { label: 'Bicycles', val: counts.bicycle_count || 0, color: 'text-cyan-400' },
          { label: 'Live FPS', val: live.fps ? `${live.fps}` : '0.0', color: 'text-emerald-400' },
        ].map((item) => (
          <div key={item.label} className="bg-slate-900/70 border border-slate-800 rounded-xl p-3.5">
            <p className="text-xs text-slate-400">{item.label}</p>
            <p className={`text-xl font-bold font-mono mt-1 ${item.color}`}>{item.val}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Class-wise Object Distribution</h3>
          <ClassDistributionChart data={classChartData} />
        </div>

        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Session FPS & Inference Latency</h3>
          <SessionPerformanceChart sessions={data?.recent_sessions || []} />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900/80 border border-slate-800 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-white">Recent Detection Sessions</h3>
            <button
              onClick={() => onNavigate('history')}
              className="text-xs text-cyan-400 hover:text-cyan-300 cursor-pointer"
            >
              View all →
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Session</th>
                  <th className="py-2 pr-3">Source</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Objects</th>
                  <th className="py-2 pr-3">Avg FPS</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {(data?.recent_sessions || []).length === 0 ? (
                  <tr>
                    <td colSpan={6} className="py-6 text-center text-slate-500">
                      No sessions yet. Start Live Detection or upload a Video to record real detections.
                    </td>
                  </tr>
                ) : (
                  data.recent_sessions.map((s) => (
                    <tr key={s.id} className="hover:bg-slate-800/40">
                      <td className="py-2.5 pr-3 font-medium text-slate-200">{s.session_name}</td>
                      <td className="py-2.5 pr-3 capitalize text-slate-400">{s.source_type}</td>
                      <td className="py-2.5 pr-3 font-mono text-xs text-cyan-400">{s.model_name}</td>
                      <td className="py-2.5 pr-3 font-mono">{s.total_objects ?? 0}</td>
                      <td className="py-2.5 pr-3 font-mono">{s.avg_fps ?? 0}</td>
                      <td className="py-2.5">
                        <span className="px-2 py-0.5 rounded-full text-xs bg-emerald-500/15 text-emerald-400">
                          {s.status}
                        </span>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white">Model & Pipeline Status</h3>
          <div className="space-y-3 text-sm">
            <div className="flex justify-between py-2 border-b border-slate-800">
              <span className="text-slate-400">Active Weights</span>
              <span className="font-mono text-cyan-400">
                {data?.model_info?.is_custom_model ? 'models/best.pt' : 'yolo11n.pt'}
              </span>
            </div>
            <div className="flex justify-between py-2 border-b border-slate-800">
              <span className="text-slate-400">Videos Analyzed</span>
              <span className="font-mono text-white">{data?.videos_processed || 0}</span>
            </div>
            <div className="flex justify-between py-2 border-b border-slate-800">
              <span className="text-slate-400">Latest Eval mAP@50</span>
              <span className="font-mono text-emerald-400">
                {data?.latest_evaluation ? `${(data.latest_evaluation.map50 * 100).toFixed(1)}%` : 'Not evaluated'}
              </span>
            </div>
            <div className="flex justify-between py-2">
              <span className="text-slate-400">Latest Training</span>
              <span className="font-mono text-slate-200">
                {data?.latest_training ? data.latest_training.status : 'None'}
              </span>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2 pt-2">
            <button
              onClick={() => onNavigate('live')}
              className="flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium cursor-pointer"
            >
              <Video className="w-3.5 h-3.5" /> Live Cam
            </button>
            <button
              onClick={() => onNavigate('training')}
              className="flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 cursor-pointer"
            >
              <Cpu className="w-3.5 h-3.5" /> Train Model
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
