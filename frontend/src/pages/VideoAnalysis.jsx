import React, { useEffect, useState } from 'react';
import { Upload, Download, Film, RefreshCw, CheckCircle2, Loader2 } from 'lucide-react';
import { api } from '../services/api';

export default function VideoAnalysis({ notify }) {
  const [videos, setVideos] = useState([]);
  const [selected, setSelected] = useState(null);
  const [uploading, setUploading] = useState(false);

  const loadVideos = async () => {
    try {
      const res = await api.getVideos();
      setVideos(res.videos || []);
      if (selected) {
        const updated = (res.videos || []).find((v) => v.id === selected.id);
        if (updated) setSelected(updated);
      } else if ((res.videos || []).length > 0) {
        setSelected(res.videos[0]);
      }
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    loadVideos();
    const timer = setInterval(loadVideos, 3000);
    return () => clearInterval(timer);
  }, []);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      const res = await api.uploadVideo(file);
      notify(`Video "${file.name}" queued for YOLO11 + ByteTrack analysis (Job #${res.analysis_id})`);
      await loadVideos();
    } catch (err) {
      notify(err.message, 'error');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Video Upload & Analysis</h2>
          <p className="text-sm text-slate-400">
            Process MP4/AVI/MOV videos frame-by-frame with YOLO11, ByteTrack IDs, counting, and CSV export
          </p>
        </div>

        <label className="flex items-center gap-2 px-4 py-2.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-sm font-medium cursor-pointer shadow-lg shadow-cyan-500/20">
          {uploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
          {uploading ? 'Uploading...' : 'Upload Video'}
          <input type="file" accept="video/*" onChange={handleUpload} className="hidden" />
        </label>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Processed Videos</h3>
            <button onClick={loadVideos} className="text-slate-400 hover:text-white cursor-pointer">
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>
          <div className="space-y-2 max-h-[520px] overflow-y-auto pr-1">
            {videos.length === 0 ? (
              <p className="text-xs text-slate-500 py-8 text-center">No videos analyzed yet.</p>
            ) : (
              videos.map((v) => (
                <button
                  key={v.id}
                  onClick={() => setSelected(v)}
                  className={`w-full text-left p-3 rounded-lg border transition-colors cursor-pointer ${
                    selected?.id === v.id
                      ? 'bg-cyan-500/10 border-cyan-500/40'
                      : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-white truncate">{v.original_filename}</span>
                    {v.status === 'completed' ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                      <Loader2 className="w-4 h-4 text-amber-400 animate-spin shrink-0" />
                    )}
                  </div>
                  <div className="flex items-center justify-between text-xs text-slate-400 mt-1.5 font-mono">
                    <span>{v.resolution || '—'}</span>
                    <span>
                      {v.processed_frames || 0}/{v.total_frames || '?'} frames
                    </span>
                  </div>
                </button>
              ))
            )}
          </div>
        </div>

        <div className="lg:col-span-2 bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
          {!selected ? (
            <div className="py-20 text-center text-slate-500 space-y-2">
              <Film className="w-12 h-12 mx-auto text-slate-600" />
              <p className="text-sm">Upload or select a video to view annotated output and analytics.</p>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-lg font-semibold text-white">{selected.original_filename}</h3>
                  <p className="text-xs text-slate-400 font-mono">
                    Status: {selected.status} • {selected.resolution} • {selected.fps} FPS • {selected.duration_sec}s
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  {selected.csv_report_path && selected.status === 'completed' && (
                    <a
                      href={api.reportDownloadUrl(selected.csv_report_path)}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
                    >
                      <Download className="w-3.5 h-3.5" /> CSV Report
                    </a>
                  )}
                  {selected.processed_video_path && selected.status === 'completed' && (
                    <a
                      href={api.processedVideoUrl(selected.processed_video_path)}
                      download
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700"
                    >
                      <Download className="w-3.5 h-3.5" /> Annotated MP4
                    </a>
                  )}
                </div>
              </div>

              {selected.status === 'processing' && (
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs text-slate-400">
                    <span>Processing frames with YOLO11 + ByteTrack...</span>
                    <span className="font-mono">
                      {selected.processed_frames || 0} / {selected.total_frames || '?'}
                    </span>
                  </div>
                  <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-cyan-500 transition-all"
                      style={{
                        width: `${
                          selected.total_frames
                            ? Math.min(100, Math.round(((selected.processed_frames || 0) / selected.total_frames) * 100))
                            : 20
                        }%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {selected.status === 'completed' && selected.processed_video_path && (
                <div className="bg-slate-950 rounded-xl border border-slate-800 overflow-hidden">
                  <video
                    key={selected.processed_video_path}
                    src={api.processedVideoUrl(selected.processed_video_path)}
                    controls
                    className="w-full max-h-[400px] mx-auto"
                  />
                </div>
              )}

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <p className="text-xs text-slate-400">Total Detections</p>
                  <p className="text-lg font-bold font-mono text-white">{selected.total_detections || 0}</p>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <p className="text-xs text-slate-400">Unique Tracks</p>
                  <p className="text-lg font-bold font-mono text-cyan-400">{selected.unique_tracks || 0}</p>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <p className="text-xs text-slate-400">Pedestrians</p>
                  <p className="text-lg font-bold font-mono text-emerald-400">{selected.person_count || 0}</p>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <p className="text-xs text-slate-400">Vehicles</p>
                  <p className="text-lg font-bold font-mono text-amber-400">{selected.vehicle_count || 0}</p>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
