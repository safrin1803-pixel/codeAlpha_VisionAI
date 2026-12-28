import React, { useEffect, useState } from 'react';
import { Save, Settings as SettingsIcon } from 'lucide-react';
import { api } from '../services/api';

export default function SettingsPage({ notify, onModelUpdated }) {
  const [settings, setSettings] = useState({
    active_model: 'auto',
    confidence_threshold: 0.35,
    iou_threshold: 0.45,
    webcam_index: 0,
    imgsz: 640,
    show_trajectories: true,
  });
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    api.getSettings().then((res) => {
      if (res.settings) setSettings((prev) => ({ ...prev, ...res.settings }));
      if (res.model_info) setModelInfo(res.model_info);
    }).catch((err) => notify(err.message, 'error'));
  }, []);

  const handleSave = async (e) => {
    e.preventDefault();
    try {
      const res = await api.updateSettings(settings);
      setModelInfo(res.model_info);
      if (onModelUpdated) onModelUpdated();
      notify('Settings saved & applied to inference engine');
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h2 className="text-2xl font-bold text-white">Settings</h2>
        <p className="text-sm text-slate-400">
          Configure YOLO11 model selection, detection thresholds, webcam device, and ByteTrack visualization
        </p>
      </div>

      <form onSubmit={handleSave} className="bg-slate-900/80 border border-slate-800 rounded-xl p-6 space-y-5">
        <div className="flex items-center gap-2 text-sm font-semibold text-white pb-2 border-b border-slate-800">
          <SettingsIcon className="w-4 h-4 text-cyan-400" /> Inference & Tracker Parameters
        </div>

        <div>
          <label className="text-xs text-slate-400 block mb-1.5">Model Selection</label>
          <select
            value={settings.active_model}
            onChange={(e) => setSettings({ ...settings, active_model: e.target.value })}
            className="w-full px-3 py-2.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white"
          >
            <option value="auto">Auto (Prefer Custom best.pt if available)</option>
            <option value="custom" disabled={!modelInfo?.custom_model_available}>
              Custom Trained Model (models/best.pt) {!modelInfo?.custom_model_available ? '— Not trained yet' : ''}
            </option>
            <option value="pretrained">Pretrained YOLO11n (COCO 6-Class Filter)</option>
          </select>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="text-xs text-slate-400 block mb-1.5">
              Confidence Threshold ({Math.round(settings.confidence_threshold * 100)}%)
            </label>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={settings.confidence_threshold}
              onChange={(e) => setSettings({ ...settings, confidence_threshold: parseFloat(e.target.value) })}
              className="w-full accent-cyan-500"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1.5">
              NMS IoU Threshold ({Math.round(settings.iou_threshold * 100)}%)
            </label>
            <input
              type="range"
              min="0.2"
              max="0.9"
              step="0.05"
              value={settings.iou_threshold}
              onChange={(e) => setSettings({ ...settings, iou_threshold: parseFloat(e.target.value) })}
              className="w-full accent-cyan-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="text-xs text-slate-400 block mb-1.5">Default Webcam Index</label>
            <input
              type="number"
              min="0"
              max="10"
              value={settings.webcam_index}
              onChange={(e) => setSettings({ ...settings, webcam_index: parseInt(e.target.value || '0', 10) })}
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white font-mono"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1.5">Input Image Size (px)</label>
            <select
              value={settings.imgsz}
              onChange={(e) => setSettings({ ...settings, imgsz: parseInt(e.target.value, 10) })}
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white font-mono"
            >
              <option value={320}>320 (Fastest CPU)</option>
              <option value={480}>480 (Balanced)</option>
              <option value={640}>640 (Standard YOLO11)</option>
            </select>
          </div>
        </div>

        <label className="flex items-center gap-2.5 text-sm text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={Boolean(settings.show_trajectories)}
            onChange={(e) => setSettings({ ...settings, show_trajectories: e.target.checked })}
            className="accent-cyan-500"
          />
          Draw ByteTrack object trajectory trails on video frames
        </label>

        <button
          type="submit"
          className="flex items-center gap-2 px-5 py-2.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-sm font-medium cursor-pointer"
        >
          <Save className="w-4 h-4" /> Save Settings
        </button>
      </form>
    </div>
  );
}
