import React, { useEffect, useState } from 'react';
import { Cpu, Play, Upload, Database, Loader2 } from 'lucide-react';
import { TrainingLossChart, TrainingMapChart } from '../charts/Charts';
import { api } from '../services/api';

export default function CustomTraining({ notify, onModelUpdated }) {
  const [runs, setRuns] = useState([]);
  const [datasetStats, setDatasetStats] = useState(null);
  const [form, setForm] = useState({ base_model: 'yolo11n.pt', epochs: 5, batch_size: 8, imgsz: 640 });
  const [starting, setStarting] = useState(false);

  const loadData = async () => {
    try {
      const [runsRes, dsRes] = await Promise.all([api.getTrainingRuns(), api.getDatasetStats()]);
      setRuns(runsRes.runs || []);
      setDatasetStats(dsRes);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadData();
    const timer = setInterval(loadData, 4000);
    return () => clearInterval(timer);
  }, []);

  const handleStartTraining = async (e) => {
    e.preventDefault();
    setStarting(true);
    try {
      const res = await api.startTraining(form);
      notify(`YOLO11 training job #${res.run_id} started`);
      await loadData();
    } catch (err) {
      notify(err.message, 'error');
    } finally {
      setStarting(false);
    }
  };

  const handleUploadBest = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const res = await api.uploadCustomModel(file);
      notify(res.message || 'Custom best.pt uploaded and activated');
      if (onModelUpdated) onModelUpdated();
    } catch (err) {
      notify(err.message, 'error');
    }
  };

  const activeRun = runs[0];
  const splits = datasetStats?.splits || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Custom YOLO11 Model Training</h2>
          <p className="text-sm text-slate-400">
            Fine-tune YOLO11 on the 6-class dataset (70/20/10 split) or import <code className="text-cyan-400">best.pt</code> from Google Colab
          </p>
        </div>
        <label className="flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-medium cursor-pointer">
          <Upload className="w-4 h-4" /> Import Colab best.pt
          <input type="file" accept=".pt" onChange={handleUploadBest} className="hidden" />
        </label>
      </div>

      {/* Dataset Summary */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Database className="w-4 h-4 text-cyan-400" /> Prepared Dataset Statistics
          </h3>
          <span
            className={`px-2.5 py-0.5 rounded-full text-xs ${
              datasetStats?.dataset_ready
                ? 'bg-emerald-500/15 text-emerald-400'
                : 'bg-amber-500/15 text-amber-400'
            }`}
          >
            {datasetStats?.dataset_ready ? 'Dataset Ready' : 'Dataset Not Prepared'}
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
            <span className="text-slate-400">Train (70%)</span>
            <p className="text-lg font-bold font-mono text-white mt-0.5">{splits.train?.images || 0} imgs</p>
          </div>
          <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
            <span className="text-slate-400">Validation (20%)</span>
            <p className="text-lg font-bold font-mono text-white mt-0.5">{splits.val?.images || 0} imgs</p>
          </div>
          <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
            <span className="text-slate-400">Test (10%)</span>
            <p className="text-lg font-bold font-mono text-white mt-0.5">{splits.test?.images || 0} imgs</p>
          </div>
          <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
            <span className="text-slate-400">Total Annotations</span>
            <p className="text-lg font-bold font-mono text-cyan-400 mt-0.5">
              {datasetStats?.total_annotations || 0} boxes
            </p>
          </div>
        </div>
      </div>

      {/* Training Config & Live Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <form onSubmit={handleStartTraining} className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Cpu className="w-4 h-4 text-cyan-400" /> Training Configuration
          </h3>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Base Pretrained Model</label>
            <select
              value={form.base_model}
              onChange={(e) => setForm({ ...form, base_model: e.target.value })}
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white"
            >
              <option value="yolo11n.pt">YOLO11n (Nano - Fastest)</option>
              <option value="yolo11s.pt">YOLO11s (Small - Balanced)</option>
              <option value="yolo11m.pt">YOLO11m (Medium - High Accuracy)</option>
            </select>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="text-xs text-slate-400 block mb-1">Epochs</label>
              <input
                type="number"
                min={1}
                max={200}
                value={form.epochs}
                onChange={(e) => setForm({ ...form, epochs: parseInt(e.target.value || '1', 10) })}
                className="w-full px-2.5 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white font-mono"
              />
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">Batch</label>
              <input
                type="number"
                min={1}
                max={64}
                value={form.batch_size}
                onChange={(e) => setForm({ ...form, batch_size: parseInt(e.target.value || '8', 10) })}
                className="w-full px-2.5 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white font-mono"
              />
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">Img Size</label>
              <input
                type="number"
                step={32}
                min={320}
                max={1280}
                value={form.imgsz}
                onChange={(e) => setForm({ ...form, imgsz: parseInt(e.target.value || '640', 10) })}
                className="w-full px-2.5 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white font-mono"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={starting || !datasetStats?.dataset_ready}
            className="w-full flex items-center justify-center gap-2 py-2.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-sm font-medium cursor-pointer"
          >
            {starting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            Start Real Training
          </button>
        </form>

        <div className="lg:col-span-2 grid grid-cols-1 gap-6">
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-3">
              Training & Validation Loss {activeRun ? `(${activeRun.run_name})` : ''}
            </h3>
            <TrainingLossChart metrics={activeRun?.metrics || []} />
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-3">mAP, Precision & Recall Progression</h3>
            <TrainingMapChart metrics={activeRun?.metrics || []} />
          </div>
        </div>
      </div>

      {/* Training Run History */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Training Runs</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="text-xs text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">Run Name</th>
                <th className="py-2 pr-4">Base Model</th>
                <th className="py-2 pr-4">Epochs</th>
                <th className="py-2 pr-4">Device</th>
                <th className="py-2 pr-4">Best mAP@50</th>
                <th className="py-2 pr-4">Best mAP@50-95</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {runs.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    No training runs recorded yet.
                  </td>
                </tr>
              ) : (
                runs.map((r) => (
                  <tr key={r.id}>
                    <td className="py-2.5 pr-4 font-medium text-white">{r.run_name}</td>
                    <td className="py-2.5 pr-4 font-mono text-cyan-400">{r.base_model}</td>
                    <td className="py-2.5 pr-4 font-mono">
                      {r.current_epoch}/{r.epochs}
                    </td>
                    <td className="py-2.5 pr-4 font-mono uppercase">{r.device}</td>
                    <td className="py-2.5 pr-4 font-mono text-emerald-400">
                      {r.best_map50 !== null ? `${(r.best_map50 * 100).toFixed(2)}%` : '—'}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-violet-400">
                      {r.best_map50_95 !== null ? `${(r.best_map50_95 * 100).toFixed(2)}%` : '—'}
                    </td>
                    <td className="py-2.5">
                      <span className="px-2 py-0.5 rounded-full text-xs bg-slate-800 text-slate-200">{r.status}</span>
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
