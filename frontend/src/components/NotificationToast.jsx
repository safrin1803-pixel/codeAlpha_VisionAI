import React from 'react';
import { CheckCircle2, AlertCircle, X } from 'lucide-react';

export default function NotificationToast({ toast, onDismiss }) {
  if (!toast) return null;
  const isError = toast.type === 'error';

  return (
    <div
      className={`fixed bottom-5 right-5 z-50 flex items-center gap-3 px-4 py-3 rounded-xl border shadow-2xl max-w-md backdrop-blur-md transition-all ${
        isError
          ? 'bg-rose-950/90 border-rose-500/40 text-rose-100'
          : 'bg-emerald-950/90 border-emerald-500/40 text-emerald-100'
      }`}
    >
      {isError ? (
        <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
      ) : (
        <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
      )}
      <p className="text-sm font-medium">{toast.message}</p>
      <button onClick={onDismiss} className="text-slate-400 hover:text-white ml-2 cursor-pointer">
        <X className="w-4 h-4" />
      </button>
    </div>
  );
}
