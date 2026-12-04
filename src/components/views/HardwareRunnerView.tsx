import React, { useEffect, useRef, useState } from 'react';
import {
  Thermometer,
  HardDrive,
  Pause,
  Play,
  Eye,
  ImagePlus,
  Cpu,
} from 'lucide-react';
import type {
  DetectionBox,
  RealInferenceResult,
} from '../../engine/yoloInference';
import type {
  BoardSpec,
  MlirConfig,
  ModelMetadata,
  TelemetrySnapshot,
} from '../../types/optimizer';

interface HardwareRunnerViewProps {
  board: BoardSpec;
  model: ModelMetadata;
  config: MlirConfig;
  confidenceThreshold: number;
  onChangeConfidence: (val: number) => void;
  sampleImageUrl: string | null;
  sampleImageName: string | null;
  onUploadSampleImage: (files: FileList) => void;
  realInference: RealInferenceResult | null;
  isInferencing: boolean;
  inferenceError: string | null;
  hasOnnxBytes: boolean;
  telemetry: TelemetrySnapshot;
}

type OverlayMode = 'INT8' | 'FP32' | 'BOTH';

const FALLBACK_FP32_BOXES: DetectionBox[] = [
  {
    classId: 0,
    label: 'person',
    score: 0.91,
    leftPct: 24.6,
    topPct: 47.2,
    widthPct: 41.5,
    heightPct: 48.5,
  },
  {
    classId: 99,
    label: 'pcb_board',
    score: 0.88,
    leftPct: 42.5,
    topPct: 43.5,
    widthPct: 13.5,
    heightPct: 16.5,
  },
  {
    classId: 98,
    label: 'multimeter',
    score: 0.85,
    leftPct: 60.4,
    topPct: 16.5,
    widthPct: 16.0,
    heightPct: 38.5,
  },
];

export const HardwareRunnerView: React.FC<HardwareRunnerViewProps> = ({
  board,
  model,
  config,
  confidenceThreshold,
  onChangeConfidence,
  sampleImageUrl,
  sampleImageName,
  onUploadSampleImage,
  realInference,
  isInferencing,
  inferenceError,
  hasOnnxBytes,
  telemetry,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [overlayMode, setOverlayMode] = useState<OverlayMode>('INT8');
  const [streaming, setStreaming] = useState(true);
  const [jitter, setJitter] = useState(0);

  useEffect(() => {
    if (!streaming) return;
    const timer = setInterval(() => {
      setJitter((Math.random() - 0.5) * 0.4);
    }, 1200);
    return () => clearInterval(timer);
  }, [streaming]);

  const liveFps = Number(Math.max(1, telemetry.fps + jitter).toFixed(1));

  const usingRealInference = Boolean(realInference && sampleImageUrl && hasOnnxBytes);
  const displayImageUrl =
    sampleImageUrl ?? '/src/assets/images/workbench_camera_feed_1796346005152.jpg';

  const mapFactor = (telemetry.quantizedMap - telemetry.baselineMap) / 100;
  const fp32Boxes: DetectionBox[] = usingRealInference
    ? realInference!.fp32Boxes
    : sampleImageUrl
    ? []
    : FALLBACK_FP32_BOXES;

  const int8Boxes: DetectionBox[] = usingRealInference
    ? realInference!.int8Boxes
    : sampleImageUrl
    ? []
    : FALLBACK_FP32_BOXES.map((b) => ({
        ...b,
        score: Number(Math.max(0.5, b.score + mapFactor).toFixed(2)),
      }));

  const visibleFp32 = fp32Boxes.filter((b) => b.score >= confidenceThreshold);
  const visibleInt8 = int8Boxes.filter((b) => b.score >= confidenceThreshold);

  const vpssPct = (telemetry.vpssMs / telemetry.totalMs) * 100;
  const tpuPct = (telemetry.tpuMs / telemetry.totalMs) * 100;
  const nmsPct = (telemetry.nmsMs / telemetry.totalMs) * 100;
  const ionPct = Math.min(
    100,
    Math.round((telemetry.ionBufferMB / telemetry.ionBudgetMB) * 100)
  );
  const tempPct = Math.min(100, Math.round((telemetry.socTempC / 85) * 100));

  return (
    <div className="p-3.5 h-full flex flex-col gap-3 overflow-y-auto bg-[#0B0D10]">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onUploadSampleImage(e.target.files);
          }
          e.target.value = '';
        }}
      />

      <div className="rounded-lg bg-[#14171D] border border-[#262A34] p-3.5 flex flex-col gap-3">
        {/* Header Row */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-xs font-semibold text-[#E6EDF3]">
              Hardware Runner — {usingRealInference ? 'Live ONNX WASM + ' : ''}
              {board.soc} Telemetry
            </span>
            <span className="text-[11px] font-mono text-[#8B949E] truncate">
              ({model.fileName} · {config.inputResolution})
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Inline Confidence Threshold Slider */}
            <label className="flex items-center gap-1.5 text-[11px] font-mono text-[#8B949E] bg-[#0B0D10] border border-[#262A34] rounded px-2 py-0.5">
              <span>Conf≥{confidenceThreshold.toFixed(2)}</span>
              <input
                type="range"
                min={0.15}
                max={0.9}
                step={0.05}
                value={confidenceThreshold}
                onChange={(e) => onChangeConfidence(Number(e.target.value))}
                className="w-16 ide-slider"
              />
            </label>

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="px-2 py-1 rounded bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-[11px] text-cyan-300 flex items-center gap-1 cursor-pointer"
            >
              <ImagePlus className="w-3 h-3" />
              <span>{sampleImageName ? 'Change Image' : 'Test Image'}</span>
            </button>

            <div className="flex items-center bg-[#0B0D10] border border-[#262A34] rounded p-0.5 text-[11px]">
              {(['INT8', 'FP32', 'BOTH'] as OverlayMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setOverlayMode(mode)}
                  className={`px-2 py-0.5 rounded font-mono transition-colors cursor-pointer ${
                    overlayMode === mode
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-[#8B949E] hover:text-[#E6EDF3]'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setStreaming((s) => !s)}
              className="px-2.5 py-1 rounded bg-[#1B2028] border border-[#262A34] hover:border-[#3A4150] text-[11px] text-[#E6EDF3] flex items-center gap-1 cursor-pointer"
            >
              {streaming ? (
                <>
                  <Pause className="w-3 h-3 text-amber-400" />
                  <span>Pause</span>
                </>
              ) : (
                <>
                  <Play className="w-3 h-3 text-emerald-400" />
                  <span>Resume</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Notice if user uploaded an image but hasn't uploaded .onnx weights yet */}
        {sampleImageUrl && !hasOnnxBytes && (
          <div className="px-3 py-1.5 rounded border border-amber-500/40 bg-amber-500/10 text-[11px] text-amber-200 flex items-center justify-between">
            <span>
              Sample image loaded ({sampleImageName}). Upload a real .onnx file on Flow Canvas to run live YOLO inference on this photo.
            </span>
          </div>
        )}
        {inferenceError && (
          <div className="px-3 py-1.5 rounded border border-amber-500/40 bg-amber-500/10 text-[11px] font-mono text-amber-200">
            ONNX Runtime error: {inferenceError}
          </div>
        )}

        {/* Main Split: Camera/Test Feed Left + Latency/Thermal Right */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5 items-stretch">
          {/* Left: Exact Aspect-Preserved Image Container with Pixel-Accurate Bounding Boxes */}
          <div className="lg:col-span-7 relative rounded-md overflow-hidden border border-[#262A34] bg-[#0B0D10] flex items-center justify-center min-h-[250px]">
            <div className="relative inline-block max-w-full max-h-[340px]">
              <img
                src={displayImageUrl}
                alt={sampleImageName || 'Hardware inference preview'}
                referrerPolicy="no-referrer"
                className="block max-w-full max-h-[340px] w-auto h-auto object-contain"
              />

              {(overlayMode === 'INT8' || overlayMode === 'BOTH') &&
                visibleInt8.map((b, idx) => (
                  <div
                    key={`int8-${idx}`}
                    style={{
                      left: `${b.leftPct}%`,
                      top: `${b.topPct}%`,
                      width: `${b.widthPct}%`,
                      height: `${b.heightPct}%`,
                    }}
                    className="absolute border-2 border-cyan-400 pointer-events-none"
                  >
                    <span className="absolute -top-4 left-0 px-1 py-0.2 bg-cyan-400 text-[#0B0D10] font-mono text-[10px] font-semibold whitespace-nowrap">
                      {b.label} {b.score.toFixed(2)}
                    </span>
                  </div>
                ))}

              {(overlayMode === 'FP32' || overlayMode === 'BOTH') &&
                visibleFp32.map((b, idx) => (
                  <div
                    key={`fp32-${idx}`}
                    style={{
                      left: `${b.leftPct}%`,
                      top: `${b.topPct}%`,
                      width: `${b.widthPct}%`,
                      height: `${b.heightPct}%`,
                    }}
                    className="absolute border-2 border-emerald-400/90 pointer-events-none"
                  >
                    {overlayMode === 'FP32' && (
                      <span className="absolute -top-4 left-0 px-1 py-0.2 bg-emerald-400 text-[#0B0D10] font-mono text-[10px] font-semibold whitespace-nowrap">
                        {b.label} {b.score.toFixed(2)}
                      </span>
                    )}
                  </div>
                ))}
            </div>

            {/* Top-left LIVE FPS & Real Inference Status */}
            <div className="absolute top-2.5 left-2.5 px-2.5 py-1 rounded bg-[#0B0D10]/85 border border-[#262A34] text-[11px] font-mono text-[#E6EDF3] flex items-center gap-1.5">
              <span
                className={`w-2 h-2 rounded-full ${
                  isInferencing
                    ? 'bg-amber-400 animate-pulse'
                    : streaming
                    ? 'bg-emerald-400'
                    : 'bg-[#6E7681]'
                }`}
              />
              <span className="tabular-nums">
                {isInferencing
                  ? 'RUNNING ONNX...'
                  : usingRealInference
                  ? `ORT-WASM (${realInference!.browserInferMs}ms) • EST ${liveFps} FPS`
                  : `${streaming ? 'EST' : 'PAUSED'} • ${liveFps} FPS`}
              </span>
            </div>

            {/* Top-right Overlay Legend */}
            <div className="absolute top-2.5 right-2.5 px-2 py-1 rounded bg-[#0B0D10]/85 border border-[#262A34] text-[10px] font-mono flex items-center gap-2">
              <Eye className="w-3 h-3 text-[#8B949E]" />
              {(overlayMode === 'FP32' || overlayMode === 'BOTH') && (
                <span className="text-emerald-400">
                  ■ FP32 ({visibleFp32.length})
                </span>
              )}
              {(overlayMode === 'INT8' || overlayMode === 'BOTH') && (
                <span className="text-cyan-400">
                  ■ {config.quantMode === 'BF16' ? 'BF16' : 'INT8'} (
                  {visibleInt8.length})
                </span>
              )}
            </div>
          </div>

          {/* Right: Per-Stage Pipeline Latency Breakdown & Thermal/ION Monitor */}
          <div className="lg:col-span-5 flex flex-col justify-between gap-3">
            <div className="rounded-md bg-[#0E1116] border border-[#262A34] p-3.5 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[#E6EDF3]">
                  Per-Stage Pipeline Latency ({board.soc})
                </span>
                {usingRealInference && (
                  <span className="text-[10px] font-mono text-cyan-400 flex items-center gap-1">
                    <Cpu className="w-3 h-3" />
                    {realInference!.outputShape.join('x')}
                  </span>
                )}
              </div>

              <div className="h-5 w-full rounded overflow-hidden flex bg-[#171B22]">
                <div
                  style={{ width: `${vpssPct}%` }}
                  title={`VPSS Preprocess: ${telemetry.vpssMs} ms`}
                  className="bg-emerald-500 h-full transition-all duration-300"
                />
                <div
                  style={{ width: `${tpuPct}%` }}
                  title={`TPU NPU Inference: ${telemetry.tpuMs} ms`}
                  className="bg-cyan-500 h-full transition-all duration-300"
                />
                <div
                  style={{ width: `${nmsPct}%` }}
                  title={`CPU RISC-V NMS: ${telemetry.nmsMs} ms`}
                  className="bg-amber-500 h-full transition-all duration-300"
                />
              </div>

              <div className="space-y-1.5 text-xs font-mono">
                <div className="flex items-center justify-between text-[#C9D1D9]">
                  <span className="flex items-center gap-2 font-sans">
                    <span className="w-2.5 h-2.5 rounded-xs bg-emerald-500 inline-block" />
                    VPSS Preprocess
                  </span>
                  <span className="tabular-nums">{telemetry.vpssMs} ms</span>
                </div>
                <div className="flex items-center justify-between text-[#C9D1D9]">
                  <span className="flex items-center gap-2 font-sans">
                    <span className="w-2.5 h-2.5 rounded-xs bg-cyan-500 inline-block" />
                    TPU NPU Inference
                  </span>
                  <span className="tabular-nums">{telemetry.tpuMs} ms</span>
                </div>
                <div className="flex items-center justify-between text-[#C9D1D9]">
                  <span className="flex items-center gap-2 font-sans">
                    <span className="w-2.5 h-2.5 rounded-xs bg-amber-500 inline-block" />
                    CPU RISC-V NMS
                  </span>
                  <span className="tabular-nums">{telemetry.nmsMs} ms</span>
                </div>
                <div className="pt-1.5 border-t border-[#262A34] flex items-center justify-between font-semibold text-[#E6EDF3]">
                  <span className="font-sans">Total Est. Latency</span>
                  <span className="tabular-nums text-emerald-400">
                    {telemetry.totalMs} ms ({liveFps} FPS)
                  </span>
                </div>
              </div>
            </div>

            <div className="rounded-md bg-[#0E1116] border border-[#262A34] p-3.5 space-y-3">
              <div className="text-xs font-medium text-[#E6EDF3]">
                SoC Thermal &amp; ION Memory Monitor
              </div>

              <div className="space-y-2.5 text-xs">
                <div className="flex items-center justify-between gap-3">
                  <span className="flex items-center gap-1.5 font-mono text-[#C9D1D9] shrink-0">
                    <Thermometer className="w-3.5 h-3.5 text-emerald-400" />
                    {board.soc} Temp: {telemetry.socTempC}°C
                  </span>
                  <div className="flex-1 h-2 rounded-full bg-[#1B2028] overflow-hidden">
                    <div
                      style={{ width: `${tempPct}%` }}
                      className={`h-full rounded-full transition-all ${
                        telemetry.socTempC > 70
                          ? 'bg-amber-500'
                          : 'bg-emerald-500'
                      }`}
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between gap-3">
                  <span className="flex items-center gap-1.5 font-mono text-[#C9D1D9] shrink-0">
                    <HardDrive className="w-3.5 h-3.5 text-cyan-400" />
                    ION Buffer: {telemetry.ionBufferMB} / {telemetry.ionBudgetMB}.0 MB
                  </span>
                  <div className="flex-1 h-2 rounded-full bg-[#1B2028] overflow-hidden">
                    <div
                      style={{ width: `${ionPct}%` }}
                      className={`h-full rounded-full transition-all ${
                        ionPct > 85 ? 'bg-amber-500' : 'bg-emerald-500'
                      }`}
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
