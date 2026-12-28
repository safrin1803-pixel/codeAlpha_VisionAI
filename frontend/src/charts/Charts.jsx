import React from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  LineChart,
  Line,
  Legend,
  Cell,
} from 'recharts';

const CLASS_COLORS = {
  Person: '#10b981',
  Car: '#3b82f6',
  Motorcycle: '#ec4899',
  Bus: '#f59e0b',
  Truck: '#8b5cf6',
  Bicycle: '#06b6d4',
};

const tooltipStyle = {
  backgroundColor: '#0f172a',
  border: '1px solid #334155',
  borderRadius: '8px',
  color: '#f8fafc',
  fontSize: '12px',
};

export function ClassDistributionChart({ data = [] }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
        <YAxis stroke="#94a3b8" fontSize={12} />
        <Tooltip contentStyle={tooltipStyle} />
        <Bar dataKey="count" radius={[6, 6, 0, 0]}>
          {data.map((entry, idx) => (
            <Cell key={idx} fill={CLASS_COLORS[entry.name] || '#38bdf8'} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function TrainingLossChart({ metrics = [] }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={metrics} margin={{ top: 10, right: 15, left: -10, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
        <YAxis stroke="#94a3b8" fontSize={12} />
        <Tooltip contentStyle={tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: '12px' }} />
        <Line type="monotone" dataKey="train_box_loss" name="Train Box Loss" stroke="#3b82f6" strokeWidth={2} dot={false} />
        <Line type="monotone" dataKey="val_box_loss" name="Val Box Loss" stroke="#f59e0b" strokeWidth={2} dot={false} />
        <Line type="monotone" dataKey="train_cls_loss" name="Train Cls Loss" stroke="#ec4899" strokeWidth={2} dot={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function TrainingMapChart({ metrics = [] }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={metrics} margin={{ top: 10, right: 15, left: -10, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
        <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={12} />
        <Tooltip contentStyle={tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: '12px' }} />
        <Line type="monotone" dataKey="map50" name="mAP@50" stroke="#10b981" strokeWidth={2} dot={false} />
        <Line type="monotone" dataKey="map50_95" name="mAP@50-95" stroke="#8b5cf6" strokeWidth={2} dot={false} />
        <Line type="monotone" dataKey="precision" name="Precision" stroke="#06b6d4" strokeWidth={1.5} dot={false} />
        <Line type="monotone" dataKey="recall" name="Recall" stroke="#f59e0b" strokeWidth={1.5} dot={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function SessionPerformanceChart({ sessions = [] }) {
  const chartData = [...sessions].reverse().map((s) => ({
    name: `#${s.id}`,
    fps: s.avg_fps || 0,
    inference_ms: s.avg_inference_ms || 0,
  }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={chartData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
        <YAxis stroke="#94a3b8" fontSize={12} />
        <Tooltip contentStyle={tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: '12px' }} />
        <Bar dataKey="fps" name="Avg FPS" fill="#10b981" radius={[4, 4, 0, 0]} />
        <Bar dataKey="inference_ms" name="Inference (ms)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
