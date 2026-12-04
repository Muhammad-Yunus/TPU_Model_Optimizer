import React, { useState } from 'react';
import {
  Terminal,
  BarChart3,
  ScanEye,
  ChevronDown,
  ChevronUp,
  Maximize2,
  Minimize2,
} from 'lucide-react';
import { generateCompilerLogs } from '../engine/mlirSimulation';
import type {
  DetectionBox,
  RealInferenceResult,
} from '../engine/yoloInference';
import type {
  BoardSpec,
  CalibDatasetInfo,
  DrawerTabId,
  LayerEntry,
  MlirConfig,
  ModelMetadata,
  TelemetrySnapshot,
} from '../types/optimizer';

interface BottomDrawerProps {
  board: BoardSpec;
  model: ModelMetadata;
  calibDataset: CalibDatasetInfo;
  config: MlirConfig;
  confidenceThreshold: number;
  realInference: RealInferenceResult | null;
  hasOnnxBytes: boolean;
  layers: LayerEntry[];
  telemetry: TelemetrySnapshot;
  selectedLayerId: string | null;
  onSelectLayerAndOpenMatrix: (layerId: string) => void;
  runtimeLogs: string[];
  height: number;
  onChangeHeight: (h: number) => void;
}

const FALLBACK_STREET_FP32: DetectionBox[] = [
  {
    classId: 0,
    label: 'person',
    score: 0.91,
    leftPct: 16,
    topPct: 42,
    widthPct: 16,
    heightPct: 36,
  },
  {
    classId: 2,
    label: 'car',
    score: 0.88,
    leftPct: 58,
    topPct: 48,
    widthPct: 21,
    heightPct: 17,
  },
];

export const BottomDrawer: React.FC<BottomDrawerProps> = ({
  board,
  model,
  calibDataset,
  config,
  confidenceThreshold,
  realInference,
  hasOnnxBytes,
  layers,
  telemetry,
  selectedLayerId,
  onSelectLayerAndOpenMatrix,
  runtimeLogs,
  height,
  onChangeHeight,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [focusedPanel, setFocusedPanel] = useState<DrawerTabId | null>(null);
  const [hoveredLayerId, setHoveredLayerId] = useState<string | null>(null);

  const compilerLogs = generateCompilerLogs(
    board,
    config,
    layers,
    telemetry,
    model,
    calibDataset
  );
  const allLogs = [...compilerLogs, ...runtimeLogs];

  const usingRealDiff = Boolean(
    realInference && calibDataset.sampleImageUrl && hasOnnxBytes
  );
  const diffImageUrl =
    calibDataset.sampleImageUrl ??
    '/src/assets/images/street_detection_diff_1796346005951.jpg';

  const deltaRatio = (telemetry.quantizedMap - telemetry.baselineMap) / 100;
  const fp32Boxes = (
    usingRealDiff
      ? realInference!.fp32Boxes
      : calibDataset.sampleImageUrl
      ? []
      : FALLBACK_STREET_FP32
  ).filter((b) => b.score >= confidenceThreshold);

  const int8Boxes = (
    usingRealDiff
      ? realInference!.int8Boxes
      : calibDataset.sampleImageUrl
      ? []
      : FALLBACK_STREET_FP32.map((b) => ({
          ...b,
          score: Number(Math.max(0.5, b.score + deltaRatio).toFixed(2)),
        }))
  ).filter((b) => b.score >= confidenceThreshold);

  const handleDragResize = (e: React.MouseEvent) => {
    e.preventDefault();
    const startY = e.clientY;
    const startH = height;

    const onMove = (moveEvent: MouseEvent) => {
      const next = Math.max(
        150,
        Math.min(380, startH + (startY - moveEvent.clientY))
      );
      onChangeHeight(next);
    };

    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };

    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  if (collapsed) {
    return (
      <div className="h-8 bg-[#11141A] border-t border-[#262A34] px-3 flex items-center justify-between text-xs shrink-0 select-none">
        <div className="flex items-center gap-4 text-[#8B949E]">
          <span className="flex items-center gap-1.5 text-[#E6EDF3] font-medium">
            <Terminal className="w-3.5 h-3.5 text-emerald-400" />
            Diagnostics
          </span>
          <span className="font-mono text-[11px]">
            mAP: {telemetry.quantizedMap}% · Min SQNR:{' '}
            {Math.min(...layers.map((l) => l.sqnrDb)).toFixed(1)} dB
          </span>
        </div>
        <button
          type="button"
          onClick={() => setCollapsed(false)}
          className="text-[#8B949E] hover:text-[#E6EDF3] flex items-center gap-1 cursor-pointer"
        >
          <ChevronUp className="w-3.5 h-3.5" />
          <span>Expand</span>
        </button>
      </div>
    );
  }

  return (
    <div
      style={{ height }}
      className="bg-[#0E1116] border-t border-[#262A34] flex flex-col shrink-0 relative"
    >
      <div
        onMouseDown={handleDragResize}
        title="Drag to resize diagnostic drawer"
        className="h-1.5 w-full cursor-row-resize hover:bg-emerald-500/40 transition-colors flex items-center justify-center shrink-0"
      >
        <div className="w-8 h-0.5 rounded-full bg-[#303642]" />
      </div>

      <div
        className={`flex-1 min-h-0 grid gap-2.5 p-2.5 pt-1 ${
          focusedPanel ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-3'
        }`}
      >
        {/* Panel 1: Bounding-Box Diff */}
        {(!focusedPanel || focusedPanel === 'bbox') && (
          <div className="rounded-md bg-[#14171D] border border-[#262A34] flex flex-col min-h-0 overflow-hidden">
            <div className="px-2.5 py-1.5 border-b border-[#262A34] flex items-center justify-between text-xs shrink-0">
              <span className="flex items-center gap-1.5 font-medium text-[#E6EDF3]">
                <ScanEye className="w-3.5 h-3.5 text-emerald-400" />
                Bounding-Box Diff {usingRealDiff ? '(ORT-WASM)' : ''}
              </span>
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-2 text-[10px] font-mono">
                  <span className="text-emerald-400">
                    ■ FP32 ({fp32Boxes.length})
                  </span>
                  <span className="text-cyan-400">
                    ■ {config.quantMode === 'BF16' ? 'BF16' : 'INT8'} (
                    {int8Boxes.length})
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    setFocusedPanel(focusedPanel === 'bbox' ? null : 'bbox')
                  }
                  className="text-[#8B949E] hover:text-white cursor-pointer"
                  title="Toggle focus"
                >
                  {focusedPanel === 'bbox' ? (
                    <Minimize2 className="w-3 h-3" />
                  ) : (
                    <Maximize2 className="w-3 h-3" />
                  )}
                </button>
              </div>
            </div>

            <div className="flex-1 min-h-0 grid grid-cols-2 gap-1 p-1.5 bg-[#0B0D10]">
              {/* FP32 Side */}
              <div className="relative rounded overflow-hidden border border-[#262A34] flex items-center justify-center bg-[#090B0E]">
                <div className="relative inline-block max-w-full max-h-full">
                  <img
                    src={diffImageUrl}
                    alt="FP32 Baseline Bounding Boxes"
                    referrerPolicy="no-referrer"
                    className="block max-w-full max-h-full w-auto h-auto object-contain"
                  />
                  {fp32Boxes.slice(0, 8).map((b, i) => (
                    <div
                      key={`dfp-${i}`}
                      style={{
                        left: `${b.leftPct}%`,
                        top: `${b.topPct}%`,
                        width: `${b.widthPct}%`,
                        height: `${b.heightPct}%`,
                      }}
                      className="absolute border border-emerald-400 pointer-events-none"
                    >
                      <span className="absolute -top-3.5 left-0 px-1 bg-emerald-500 text-[#07130E] font-mono text-[8px] font-semibold whitespace-nowrap">
                        {b.label} {b.score.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
                <div className="absolute bottom-1 inset-x-0 text-center pointer-events-none">
                  <span className="px-1.5 py-0.5 rounded bg-[#0B0D10]/85 text-[10px] font-mono text-emerald-300">
                    FP32
                  </span>
                </div>
              </div>

              {/* INT8/BF16 Side */}
              <div className="relative rounded overflow-hidden border border-[#262A34] flex items-center justify-center bg-[#090B0E]">
                <div className="relative inline-block max-w-full max-h-full">
                  <img
                    src={diffImageUrl}
                    alt="Quantized INT8 Bounding Boxes"
                    referrerPolicy="no-referrer"
                    className="block max-w-full max-h-full w-auto h-auto object-contain"
                  />
                  {int8Boxes.slice(0, 8).map((b, i) => (
                    <div
                      key={`di8-${i}`}
                      style={{
                        left: `${b.leftPct}%`,
                        top: `${b.topPct}%`,
                        width: `${b.widthPct}%`,
                        height: `${b.heightPct}%`,
                      }}
                      className="absolute border border-cyan-400 pointer-events-none"
                    >
                      <span className="absolute -top-3.5 left-0 px-1 bg-cyan-400 text-[#07130E] font-mono text-[8px] font-semibold whitespace-nowrap">
                        {b.label} {b.score.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
                <div className="absolute bottom-1 inset-x-0 text-center pointer-events-none">
                  <span className="px-1.5 py-0.5 rounded bg-[#0B0D10]/85 text-[10px] font-mono text-cyan-300">
                    {config.quantMode === 'BF16' ? 'BF16' : 'INT8'}
                  </span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Panel 2: Layer SQNR Sensitivity */}
        {(!focusedPanel || focusedPanel === 'sqnr') && (
          <div className="rounded-md bg-[#14171D] border border-[#262A34] flex flex-col min-h-0 overflow-hidden">
            <div className="px-2.5 py-1.5 border-b border-[#262A34] flex items-center justify-between text-xs shrink-0">
              <span className="flex items-center gap-1.5 font-medium text-[#E6EDF3]">
                <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
                Layer SQNR Sensitivity
              </span>
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-mono text-[#8B949E] truncate max-w-[150px]">
                  {hoveredLayerId
                    ? (() => {
                        const l = layers.find((x) => x.id === hoveredLayerId);
                        return l ? `${l.id}: ${l.sqnrDb}dB` : '';
                      })()
                    : 'Click bar to edit'}
                </span>
                <button
                  type="button"
                  onClick={() =>
                    setFocusedPanel(focusedPanel === 'sqnr' ? null : 'sqnr')
                  }
                  className="text-[#8B949E] hover:text-white cursor-pointer"
                  title="Toggle focus"
                >
                  {focusedPanel === 'sqnr' ? (
                    <Minimize2 className="w-3 h-3" />
                  ) : (
                    <Maximize2 className="w-3 h-3" />
                  )}
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto px-2.5 py-2 space-y-1 bg-[#0E1116]">
              {layers.map((layer) => {
                const widthPct = Math.min(
                  100,
                  Math.round((layer.sqnrDb / 48) * 100)
                );
                const isLow = layer.sqnrDb < 20;
                const isBf16 = layer.precision === 'BF16';
                const isSelected = selectedLayerId === layer.id;

                return (
                  <button
                    key={layer.id}
                    type="button"
                    onMouseEnter={() => setHoveredLayerId(layer.id)}
                    onMouseLeave={() => setHoveredLayerId(null)}
                    onClick={() => onSelectLayerAndOpenMatrix(layer.id)}
                    className={`w-full flex items-center gap-2 text-[10px] font-mono rounded px-1 py-0.5 transition-colors cursor-pointer ${
                      isSelected ? 'bg-[#1D232E]' : 'hover:bg-[#161B23]'
                    }`}
                  >
                    <span className="w-20 text-right text-[#8B949E] shrink-0 truncate">
                      {layer.shortLabel}
                    </span>
                    <div className="flex-1 h-2.5 bg-[#171B22] rounded-xs overflow-hidden flex">
                      <div
                        style={{ width: `${widthPct}%` }}
                        className={`h-full transition-all duration-300 ${
                          isLow
                            ? 'bg-amber-500'
                            : isBf16
                            ? 'bg-emerald-400'
                            : 'bg-gradient-to-r from-emerald-500 to-cyan-500'
                        }`}
                      />
                    </div>
                    <span
                      className={`w-10 text-right tabular-nums shrink-0 ${
                        isLow ? 'text-amber-300' : 'text-[#C9D1D9]'
                      }`}
                    >
                      {layer.sqnrDb.toFixed(1)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Panel 3: Compiler Log */}
        {(!focusedPanel || focusedPanel === 'log') && (
          <div className="rounded-md bg-[#14171D] border border-[#262A34] flex flex-col min-h-0 overflow-hidden">
            <div className="px-2.5 py-1.5 border-b border-[#262A34] flex items-center justify-between text-xs shrink-0">
              <span className="flex items-center gap-1.5 font-medium text-[#E6EDF3]">
                <Terminal className="w-3.5 h-3.5 text-emerald-400" />
                Compiler Log
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setFocusedPanel(focusedPanel === 'log' ? null : 'log')
                  }
                  className="text-[#8B949E] hover:text-white cursor-pointer"
                  title="Toggle focus"
                >
                  {focusedPanel === 'log' ? (
                    <Minimize2 className="w-3 h-3" />
                  ) : (
                    <Maximize2 className="w-3 h-3" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => setCollapsed(true)}
                  className="text-[#8B949E] hover:text-white cursor-pointer"
                  title="Collapse diagnostic drawer"
                >
                  <ChevronDown className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-2.5 bg-[#0B0D10] font-mono text-[11px] leading-relaxed space-y-1">
              {allLogs.map((line, i) => {
                const isSuccess =
                  line.startsWith('[SUCCESS]') ||
                  line.startsWith('[OK]') ||
                  line.startsWith('[READY]') ||
                  line.startsWith('[ORT-WASM]');
                const isWarn = line.startsWith('[WARN]');
                const isDeploy =
                  line.startsWith('[SSH]') ||
                  line.startsWith('[CVI_TDL]') ||
                  line.startsWith('[ONNX]');
                return (
                  <div
                    key={i}
                    className={`break-all ${
                      isSuccess
                        ? 'text-emerald-400'
                        : isWarn
                        ? 'text-amber-300'
                        : isDeploy
                        ? 'text-cyan-300'
                        : 'text-[#8B949E]'
                    }`}
                  >
                    {line}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
