'use client'

interface ConfidenceSliderProps {
  value: number
  onChange: (value: number) => void
}

export default function ConfidenceSlider({ value, onChange }: ConfidenceSliderProps) {
  return (
    <div>
      <div className="flex items-center justify-between mb-3">
        <span className="text-[12px] font-bold text-gray-700">
          Confidence Threshold
        </span>
        <span className="text-[12px] font-black text-[#111827]">
          {value}%
        </span>
      </div>

      <div className="relative mb-2">
        <input
          type="range"
          min={0}
          max={100}
          value={value}
          onChange={e => onChange(Number(e.target.value))}
          className="w-full h-1.5 rounded-full appearance-none cursor-pointer bg-gray-200"
          style={{
            background: `linear-gradient(to right, #111827 ${value}%, #e5e7eb ${value}%)`,
            outline: 'none',
          }}
        />
        <style jsx>{`
          input[type='range']::-webkit-slider-thumb {
            appearance: none;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: white;
            border: 2px solid #111827;
            cursor: pointer;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
          }
        `}</style>
      </div>

      <div className="flex justify-between text-[10px] font-bold text-gray-400">
        <span>50%</span>
        <span>100%</span>
      </div>
    </div>
  )
}
