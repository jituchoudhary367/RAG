'use client'

export default function SystemStatus() {
  return (
    <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
      <div className="flex items-center gap-2 mb-2">
        <div className="w-2 h-2 rounded-full animate-pulse-dot bg-[#10b981]" />
        <span className="text-[12px] font-bold text-gray-700">System Status</span>
      </div>
      <div className="text-[11px] font-medium text-gray-500 mb-3">
        All systems operational
      </div>
      {/* Mini sparkline */}
      <svg width="100%" height="24" viewBox="0 0 140 24">
        <polyline
          points="0,20 15,16 30,18 45,10 60,14 75,8 90,12 105,6 120,10 140,8"
          fill="none"
          stroke="#10b981"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          opacity="0.8"
        />
      </svg>
    </div>
  )
}
