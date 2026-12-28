import React, { useEffect, useState } from 'react';
import { Crosshair, RefreshCw } from 'lucide-react';
import { api } from '../services/api';

export default function ObjectTracking({ notify }) {
  const [sessions, setSessions] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [detail, setDetail] = useState(null);

  const loadSessions = async () => {
    try {
      const res = await api.getSessions(25);
      const list = res.sessions || [];
      setSessions(list);
      if (!selectedId && list.length > 0) {
        setSelectedId(list[0].id);
      }
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    loadSessions();
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    api.getSessionDetail(selectedId).then(setDetail).catch((err) => notify(err.message, 'error'));
  }, [selectedId]);

  const tracks = detail?.tracks || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Object Tracking (ByteTrack)</h2>
          <p className="text-sm text-slate-400">
            Inspect unique tracking IDs, frame persistence, confidence, and trajectory coordinates
          </p>
        </div>
        <div className="flex items-center gap-3">
          <select
            value={selectedId || ''}
            onChange={(e) => setSelectedId(Number(e.target.value))}
            className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-white"
          >
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                #{s.id} — {s.session_name}
              </option>
            ))}
          </select>
          <button
            onClick={loadSessions}
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Crosshair className="w-4 h-4 text-cyan-400" /> Tracked Object Registry ({tracks.length} unique IDs)
          </h3>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="text-xs text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2.5 pr-4">Track ID</th>
                <th className="py-2.5 pr-4">Class</th>
                <th className="py-2.5 pr-4">First Frame</th>
                <th className="py-2.5 pr-4">Last Frame</th>
                <th className="py-2.5 pr-4">Frames Visible</th>
                <th className="py-2.5 pr-4">Avg Confidence</th>
                <th className="py-2.5 pr-4">Line Crossed</th>
                <th className="py-2.5">Trajectory Points</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {tracks.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-500">
                    No tracking records for this session yet.
                  </td>
                </tr>
              ) : (
                tracks.map((t) => {
                  let pts = [];
                  try {
                    pts = JSON.parse(t.trajectory_json || '[]');
                  } catch {
                    pts = [];
                  }
                  return (
                    <tr key={t.id} className="hover:bg-slate-800/40">
                      <td className="py-2.5 pr-4 font-mono text-cyan-400 font-semibold">ID #{t.track_id}</td>
                      <td className="py-2.5 pr-4 font-medium text-white">{t.class_name}</td>
                      <td className="py-2.5 pr-4 font-mono text-slate-300">{t.first_seen_frame}</td>
                      <td className="py-2.5 pr-4 font-mono text-slate-300">{t.last_seen_frame}</td>
                      <td className="py-2.5 pr-4 font-mono text-slate-200">{t.total_frames_visible}</td>
                      <td className="py-2.5 pr-4 font-mono text-emerald-400">
                        {(t.avg_confidence * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-4">
                        {t.crossed_line ? (
                          <span className="px-2 py-0.5 rounded-full text-xs bg-emerald-500/15 text-emerald-400">
                            Yes ({t.crossing_direction || 'crossed'})
                          </span>
                        ) : (
                          <span className="text-xs text-slate-500">No</span>
                        )}
                      </td>
                      <td className="py-2.5 font-mono text-xs text-slate-400">{pts.length} pts</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
