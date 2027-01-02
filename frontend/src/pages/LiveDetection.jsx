import React, { useEffect, useState } from 'react';
import { Play, Pause, Square, Camera, Image as ImageIcon, Upload } from 'lucide-react';
import { api } from '../services/api';

export default function LiveDetection({ notify }) {
  const [status, setStatus] = useState({ status: 'stopped', detections: [], counts: {}, fps: 0, inference_ms: 0 });
  const [conf, setConf] = useState(0.35);
  const [webcamIndex, setWebcamIndex] = useState(0);
  const [imgResult, setImgResult] = useState(null);
  const [imgLoading, setImgLoading] = useState(false);

  const pollStatus = async () => {
    try {
      const s = await api.getWebcamStatus();
      setStatus(s);
    } catch {
      // ignore transient polling error
    }
  };

  useEffect(() => {
    api.getSettings().then((res) => {
      if (res.settings?.confidence_threshold !== undefined) setConf(res.settings.confidence_threshold);
      if (res.settings?.webcam_index !== undefined) setWebcamIndex(res.settings.webcam_index);
    }).catch(() => {});
    pollStatus();
    const timer = setInterval(pollStatus, 800);
    return () => clearInterval(timer);
  }, []);

  const handleStart = async () => {
    try {
      const res = await api.startWebcam(webcamIndex);
      setStatus(res);
      notify('Live webcam detection started');
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  const handlePauseResume = async () => {
    try {
      const res = status.status === 'paused' ? await api.resumeWebcam() : await api.pauseWebcam();
      setStatus(res);
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  const handleStop = async () => {
    try {
      const res = await api.stopWebcam();
      setStatus(res);
      notify('Webcam session stopped & saved to database');
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  const handleScreenshot = async () => {
    try {
      const res = await api.captureScreenshot();
      notify(`Screenshot saved: ${res.filename}`);
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  const handleConfChange = async (val) => {
    const num = parseFloat(val);
    setConf(num);
    try {
      await api.updateSettings({ confidence_threshold: num });
    } catch {
      // ignore
    }
  };

  const handleImageUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImgLoading(true);
    try {
      const res = await api.detectImage(file, conf);
      setImgResult(res);
      notify(`Detected ${res.detections.length} objects in ${res.inference_ms} ms`);
    } catch (err) {
      notify(err.message, 'error');
    } finally {
      setImgLoading(false);
    }
  };

  const isRunning = status.status === 'running' || status.status === 'paused';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Live Object Detection</h2>
          <p className="text-sm text-slate-400">
            Real-time YOLO11 + ByteTrack inference on webcam stream or single image test
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="number"
            min={0}
            max={5}
            value={webcamIndex}
            onChange={(e) => setWebcamIndex(parseInt(e.target.value || '0', 10))}
            className="w-20 px-2.5 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-white font-mono"
            title="Camera Index"
          />
          {!isRunning ? (
            <button
              onClick={handleStart}
              className="flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-medium cursor-pointer"
            >
              <Play className="w-4 h-4" /> Start Webcam
            </button>
          ) : (
            <>
              <button
                onClick={handlePauseResume}
                className="flex items-center gap-2 px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-sm font-medium cursor-pointer"
              >
                <Pause className="w-4 h-4" /> {status.status === 'paused' ? 'Resume' : 'Pause'}
              </button>
              <button
                onClick={handleStop}
                className="flex items-center gap-2 px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-sm font-medium cursor-pointer"
              >
                <Square className="w-4 h-4" /> Stop
              </button>
              <button
                onClick={handleScreenshot}
                className="flex items-center gap-2 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-sm border border-slate-700 cursor-pointer"
              >
                <Camera className="w-4 h-4" /> Capture
              </button>
            </>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900/80 border border-slate-800 rounded-xl overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
            <span className="text-sm font-medium text-slate-200">Live Camera Feed</span>
            <div className="flex items-center gap-4 text-xs font-mono">
              <span className="text-emerald-400">FPS: {status.fps || 0}</span>
              <span className="text-cyan-400">Latency: {status.inference_ms || 0} ms</span>
              <span className="text-slate-300">Tracks: {status.active_tracks || 0}</span>
            </div>
          </div>
          <div className="aspect-video bg-slate-950 flex items-center justify-center relative">
            {isRunning ? (
              <img
                src={api.webcamFeedUrl()}
                alt="Live YOLO11 Detection Feed"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-center p-8 space-y-2">
                <Camera className="w-12 h-12 text-slate-600 mx-auto" />
                <p className="text-slate-400 text-sm">
                  {status.error || 'Click "Start Webcam" to begin real-time YOLO11 detection & ByteTrack tracking.'}
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="space-y-4">
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex justify-between text-sm">
              <span className="text-slate-300 font-medium">Confidence Threshold</span>
              <span className="font-mono text-cyan-400">{Math.round(conf * 100)}%</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={conf}
              onChange={(e) => handleConfChange(e.target.value)}
              className="w-full accent-cyan-500 cursor-pointer"
            />
          </div>

          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4">
            <h3 className="text-sm font-semibold text-white mb-3">Live Frame Detections ({status.detections?.length || 0})</h3>
            <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
              {(status.detections || []).length === 0 ? (
                <p className="text-xs text-slate-500">No active detections in current frame.</p>
              ) : (
                status.detections.map((d, idx) => (
                  <div key={idx} className="flex items-center justify-between text-xs bg-slate-950/70 px-3 py-2 rounded-lg border border-slate-800">
                    <div className="flex items-center gap-2">
                      {d.track_id !== null && (
                        <span className="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-mono">
                          #{d.track_id}
                        </span>
                      )}
                      <span className="font-medium text-slate-200">{d.class_name}</span>
                    </div>
                    <span className="font-mono text-emerald-400">{(d.confidence * 100).toFixed(1)}%</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Single Image Test Bench */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <ImageIcon className="w-4 h-4 text-cyan-400" /> Quick Image Inference Test
            </h3>
            <p className="text-xs text-slate-400">Upload a JPG/PNG image to test YOLO11 detection immediately without a webcam.</p>
          </div>
          <label className="flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-sm font-medium cursor-pointer">
            <Upload className="w-4 h-4" />
            {imgLoading ? 'Running YOLO11...' : 'Upload Image'}
            <input type="file" accept="image/*" onChange={handleImageUpload} className="hidden" />
          </label>
        </div>

        {imgResult && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 pt-2">
            <div className="lg:col-span-2 bg-slate-950 rounded-xl border border-slate-800 overflow-hidden">
              <img
                src={imgResult.annotated_image || imgResult.annotated_url}
                alt="Annotated Detection"
                className="w-full max-h-96 object-contain mx-auto"
              />
            </div>
            <div className="bg-slate-950/70 rounded-xl border border-slate-800 p-4 space-y-3">
              <div className="flex justify-between text-xs">
                <span className="text-slate-400">Inference Time</span>
                <span className="font-mono text-cyan-400">{imgResult.inference_ms} ms</span>
              </div>
              <div className="space-y-1.5">
                {Object.entries(imgResult.counts || {}).map(([cls, cnt]) => (
                  <div key={cls} className="flex justify-between text-sm">
                    <span className="text-slate-300">{cls}</span>
                    <span className="font-mono font-semibold text-white">{cnt}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
