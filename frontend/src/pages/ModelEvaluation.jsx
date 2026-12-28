import React, { useEffect, useState } from 'react';
import { Award, Play, Loader2 } from 'lucide-react';
import MetricCard from '../components/MetricCard';
import { api } from '../services/api';

export default function ModelEvaluation({ notify }) {
  const [evals, setEvals] = useState([]);
  const [split, setSplit] = useState('test');
  const [running, setRunning] = useState(false);

  const loadEvals = async () => {
    try {
      const res = await api.getEvaluations();
      setEvals(res.evaluations || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadEvals();
  }, []);

  const handleRunEval = async () => {
    setRunning(true);
    try {
      await api.runEvaluation({ split });
      notify(`Model evaluation on "${split}" split completed`);
      await loadEvals();
    } catch (err) {
      notify(err.message, 'error');
    } finally {
      setRunning(false);
    }
  };

  const latest = evals[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Model Evaluation</h2>
          <p className="text-sm text-slate-400">
            Real mAP@50, mAP@50-95, Precision, Recall, Confusion Matrix & PR Curves on validation/test data
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={split}
            onChange={(e) => setSplit(e.target.value)}
            className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-white"
          >
            <option value="test">Test Split (10%)</option>
            <option value="val">Validation Split (20%)</option>
          </select>
          <button
            onClick={handleRunEval}
            disabled={running}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-sm font-medium cursor-pointer"
          >
            {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            Run Evaluation
          </button>
        </div>
      </div>

      {!latest ? (
        <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-12 text-center text-slate-400">
          No evaluation results yet. Click "Run Evaluation" to evaluate your model on the dataset.
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard title="mAP@50" value={`${(latest.map50 * 100).toFixed(2)}%`} icon={Award} accent="emerald" />
            <MetricCard title="mAP@50-95" value={`${(latest.map50_95 * 100).toFixed(2)}%`} icon={Award} accent="violet" />
            <MetricCard title="Precision" value={`${(latest.precision * 100).toFixed(2)}%`} icon={Award} accent="cyan" />
            <MetricCard title="Recall" value={`${(latest.recall * 100).toFixed(2)}%`} icon={Award} accent="amber" />
          </div>

          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Per-Class Performance</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Class</th>
                    <th className="py-2 pr-4">Precision</th>
                    <th className="py-2 pr-4">Recall</th>
                    <th className="py-2 pr-4">mAP@50</th>
                    <th className="py-2">mAP@50-95</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {(latest.per_class || []).map((c) => (
                    <tr key={c.class_id}>
                      <td className="py-2.5 pr-4 font-medium text-white">{c.class_name}</td>
                      <td className="py-2.5 pr-4 font-mono text-cyan-400">{(c.precision * 100).toFixed(1)}%</td>
                      <td className="py-2.5 pr-4 font-mono text-amber-400">{(c.recall * 100).toFixed(1)}%</td>
                      <td className="py-2.5 pr-4 font-mono text-emerald-400">{(c.map50 * 100).toFixed(1)}%</td>
                      <td className="py-2.5 font-mono text-violet-400">{(c.map50_95 * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {latest.confusion_matrix_path && (
              <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
                <h3 className="text-sm font-semibold text-white mb-3">Confusion Matrix</h3>
                <img
                  src={api.evalPlotUrl(latest.confusion_matrix_path)}
                  alt="Confusion Matrix"
                  className="w-full rounded-lg border border-slate-800"
                />
              </div>
            )}
            {latest.pr_curve_path && (
              <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
                <h3 className="text-sm font-semibold text-white mb-3">Precision-Recall Curve</h3>
                <img
                  src={api.evalPlotUrl(latest.pr_curve_path)}
                  alt="PR Curve"
                  className="w-full rounded-lg border border-slate-800"
                />
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
