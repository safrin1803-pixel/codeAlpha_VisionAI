import React, { useEffect, useState } from 'react';
import { Download, History, RefreshCw } from 'lucide-react';
import { api } from '../services/api';

export default function DetectionHistory({ notify }) {
  const [sessions, setSessions] = useState([]);

  const load = async () => {
    try {
      const res = await api.getSessions(100);
      setSessions(res.sessions || []);
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Detection History</h2>
          <p className="text-sm text-slate-400">
            Complete audit log of webcam and video analysis sessions stored in SQLite with CSV export
          </p>
        </div>
        <button
          onClick={load}
          className="flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-sm text-slate-200 border border-slate-700 cursor-pointer"
        >
          <RefreshCw className="w-4 h-4" /> Refresh
        </button>
      </div>

      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="text-xs text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2.5 pr-3">ID</th>
                <th className="py-2.5 pr-3">Session Name</th>
                <th className="py-2.5 pr-3">Source</th>
                <th className="py-2.5 pr-3">Model</th>
                <th className="py-2.5 pr-3">Frames</th>
                <th className="py-2.5 pr-3">Persons</th>
                <th className="py-2.5 pr-3">Vehicles</th>
                <th className="py-2.5 pr-3">Avg FPS</th>
                <th className="py-2.5">Export</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {sessions.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-slate-500">
                    <History className="w-8 h-8 mx-auto mb-2 text-slate-600" />
                    No detection sessions recorded yet.
                  </td>
                </tr>
              ) : (
                sessions.map((s) => (
                  <tr key={s.id} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-3 font-mono text-slate-400">#{s.id}</td>
                    <td className="py-2.5 pr-3 font-medium text-white">{s.session_name}</td>
                    <td className="py-2.5 pr-3 capitalize text-slate-300">{s.source_type}</td>
                    <td className="py-2.5 pr-3 font-mono text-xs text-cyan-400">{s.model_name}</td>
                    <td className="py-2.5 pr-3 font-mono">{s.total_frames}</td>
                    <td className="py-2.5 pr-3 font-mono text-emerald-400">{s.person_count ?? 0}</td>
                    <td className="py-2.5 pr-3 font-mono text-amber-400">{s.vehicle_count ?? 0}</td>
                    <td className="py-2.5 pr-3 font-mono">{s.avg_fps}</td>
                    <td className="py-2.5">
                      <a
                        href={api.sessionCsvUrl(s.id)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-xs text-cyan-300 border border-slate-700"
                      >
                        <Download className="w-3 h-3" /> CSV
                      </a>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
