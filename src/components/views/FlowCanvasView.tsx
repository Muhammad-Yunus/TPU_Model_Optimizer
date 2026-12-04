import React, { useRef, useState } from 'react';
import {
  FileCode2,
  Database,
  Cpu,
  ShieldCheck,
  Rocket,
  AlertTriangle,
  CheckCircle2,
  Sliders,
  Upload,
  ImagePlus,
} from 'lucide-react';
import { PRESET_MODELS } from '../../engine/mlirSimulation';
import type {
  BoardSpec,
  CalibDatasetInfo,
  MlirConfig,
  ModelMetadata,
  TelemetrySnapshot,
} from '../../types/optimizer';

interface FlowCanvasViewProps {
  board: BoardSpec;
  model: ModelMetadata;
  onSelectPresetModel: (presetId: string) => void;
  onUploadOnnxFile: (file: File) => void;
  onLoadRemoteOnnx: () => void;
  isFetchingOnnx: boolean;
  calibDataset: CalibDatasetInfo;
  onUploadCalibImages: (files: FileList) => void;
  config: MlirConfig;
  onChangeConfig: (patch: Partial<MlirConfig>) => void;
  telemetry: TelemetrySnapshot;
  isGateApproved: boolean;
  onToggleGateApproved: (approved: boolean) => void;
  onRunPipeline: () => void;
}

type NodeKey = 'onnx' | 'calib' | 'mlir' | 'gate' | 'deploy';

interface NodePos {
  x: number;
  y: number;
}

const DEFAULT_POSITIONS: Record<NodeKey, NodePos> = {
  onnx: { x: 36, y: 34 },
  calib: { x: 36, y: 170 },
  mlir: { x: 255, y: 102 },
  gate: { x: 475, y: 102 },
  deploy: { x: 690, y: 102 },
};

const NODE_WIDTH = 176;
const NODE_HEIGHT = 82;

export const FlowCanvasView: React.FC<FlowCanvasViewProps> = ({
  board,
  model,
  onSelectPresetModel,
  onUploadOnnxFile,
  onLoadRemoteOnnx,
  isFetchingOnnx,
  calibDataset,
  onUploadCalibImages,
  config,
  onChangeConfig,
  telemetry,
  isGateApproved,
  onToggleGateApproved,
  onRunPipeline,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const onnxInputRef = useRef<HTMLInputElement>(null);
  const calibInputRef = useRef<HTMLInputElement>(null);

  const [positions, setPositions] =
    useState<Record<NodeKey, NodePos>>(DEFAULT_POSITIONS);
  const [selectedNode, setSelectedNode] = useState<NodeKey>('onnx');
  const [dragging, setDragging] = useState<{
    key: NodeKey;
    offsetX: number;
    offsetY: number;
  } | null>(null);

  const handlePointerDown = (e: React.PointerEvent, key: NodeKey) => {
    setSelectedNode(key);
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;
    const nodePos = positions[key];
    setDragging({
      key,
      offsetX: e.clientX - rect.left - nodePos.x,
      offsetY: e.clientY - rect.top - nodePos.y,
    });
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!dragging || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const nx = Math.max(
      12,
      Math.min(
        rect.width - NODE_WIDTH - 12,
        e.clientX - rect.left - dragging.offsetX
      )
    );
    const ny = Math.max(
      12,
      Math.min(
        rect.height - NODE_HEIGHT - 54,
        e.clientY - rect.top - dragging.offsetY
      )
    );
    setPositions((prev) => ({
      ...prev,
      [dragging.key]: { x: Math.round(nx), y: Math.round(ny) },
    }));
  };

  const handlePointerUp = () => {
    setDragging(null);
  };

  const makeCurve = (x1: number, y1: number, x2: number, y2: number): string => {
    const dx = Math.max(48, Math.abs(x2 - x1) * 0.45);
    return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
  };

  const makeFeedbackLoop = (
    fromX: number,
    fromY: number,
    toX: number,
    toY: number,
    dropY: number
  ): string => {
    return `M ${fromX} ${fromY} C ${fromX - 25} ${fromY + 28}, ${
      fromX - 25
    } ${dropY}, ${fromX - 55} ${dropY} L ${toX + 55} ${dropY} C ${
      toX + 20
    } ${dropY}, ${toX + 20} ${toY + 24}, ${toX} ${toY}`;
  };

  const onnxOut = {
    x: positions.onnx.x + NODE_WIDTH,
    y: positions.onnx.y + 42,
  };
  const calibOut = {
    x: positions.calib.x + NODE_WIDTH,
    y: positions.calib.y + 42,
  };
  const mlirIn1 = { x: positions.mlir.x, y: positions.mlir.y + 30 };
  const mlirIn2 = { x: positions.mlir.x, y: positions.mlir.y + 50 };
  const mlirOut = {
    x: positions.mlir.x + NODE_WIDTH,
    y: positions.mlir.y + 36,
  };
  const mlirLoopIn = { x: positions.mlir.x, y: positions.mlir.y + 66 };
  const gateIn = { x: positions.gate.x, y: positions.gate.y + 36 };
  const gateOut = {
    x: positions.gate.x + NODE_WIDTH,
    y: positions.gate.y + 36,
  };
  const gateLoopIn = { x: positions.gate.x, y: positions.gate.y + 60 };
  const deployIn = { x: positions.deploy.x, y: positions.deploy.y + 36 };
  const deployLoopIn = { x: positions.deploy.x, y: positions.deploy.y + 60 };

  const mlirTitle =
    config.quantMode === 'BF16'
      ? 'TPU-MLIR BF16'
      : config.quantMode === 'Mixed Precision'
      ? 'TPU-MLIR Mixed'
      : 'TPU-MLIR INT8';

  return (
    <div
      ref={containerRef}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerLeave={handlePointerUp}
      className="relative w-full h-full min-h-[300px] flow-dot-grid overflow-hidden select-none flex flex-col justify-between"
    >
      {/* Hidden File Inputs */}
      <input
        ref={onnxInputRef}
        type="file"
        accept=".onnx"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onUploadOnnxFile(f);
          e.target.value = '';
        }}
      />
      <input
        ref={calibInputRef}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onUploadCalibImages(e.target.files);
          }
          e.target.value = '';
        }}
      />

      {/* Validation Banner */}
      {telemetry.validationWarnings.length > 0 && (
        <div className="mx-3 mt-2.5 z-20 flex items-center justify-between gap-3 px-3 py-1.5 rounded border border-amber-500/40 bg-amber-500/10 text-xs text-amber-200">
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            <span className="truncate">{telemetry.validationWarnings[0]}</span>
          </div>
          <button
            type="button"
            onClick={() => setPositions(DEFAULT_POSITIONS)}
            className="text-[11px] font-mono text-amber-300 hover:underline shrink-0 cursor-pointer"
          >
            Reset Layout
          </button>
        </div>
      )}

      {/* Interactive SVG Connections + Nodes */}
      <div className="relative flex-1 w-full h-full">
        <svg className="absolute inset-0 w-full h-full pointer-events-none">
          <path
            d={makeCurve(onnxOut.x, onnxOut.y, mlirIn1.x, mlirIn1.y)}
            fill="none"
            stroke="#566070"
            strokeWidth={1.6}
          />
          <path
            d={makeCurve(calibOut.x, calibOut.y, mlirIn2.x, mlirIn2.y)}
            fill="none"
            stroke="#566070"
            strokeWidth={1.6}
          />
          <path
            d={makeCurve(mlirOut.x, mlirOut.y, gateIn.x, gateIn.y)}
            fill="none"
            stroke="#10B981"
            strokeWidth={1.8}
          />
          <path
            d={makeCurve(gateOut.x, gateOut.y, deployIn.x, deployIn.y)}
            fill="none"
            stroke={isGateApproved ? '#06B6D4' : '#4B5563'}
            strokeWidth={1.8}
            strokeDasharray={isGateApproved ? undefined : '5 4'}
          />
          <path
            d={makeFeedbackLoop(
              gateLoopIn.x,
              gateLoopIn.y,
              mlirLoopIn.x,
              mlirLoopIn.y,
              250
            )}
            fill="none"
            stroke="#3B4252"
            strokeWidth={1.3}
          />
          <path
            d={makeFeedbackLoop(
              deployLoopIn.x,
              deployLoopIn.y,
              mlirLoopIn.x,
              mlirLoopIn.y,
              274
            )}
            fill="none"
            stroke="#3B4252"
            strokeWidth={1.3}
          />
        </svg>

        {/* Node 1: ONNX Model */}
        <div
          style={{
            transform: `translate(${positions.onnx.x}px, ${positions.onnx.y}px)`,
            width: NODE_WIDTH,
          }}
          onPointerDown={(e) => handlePointerDown(e, 'onnx')}
          className={`absolute top-0 left-0 rounded-lg bg-[#14171D] border transition-colors cursor-grab active:cursor-grabbing ${
            selectedNode === 'onnx'
              ? 'border-cyan-400 shadow-[0_0_0_1px_rgba(6,182,212,0.3)]'
              : 'border-[#262A34] hover:border-[#3A4150]'
          }`}
        >
          <div className="px-2.5 py-2 border-b border-[#262A34] flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <FileCode2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              <span className="text-xs font-medium text-[#E6EDF3] truncate">
                {model.fileName}
              </span>
            </div>
            <button
              type="button"
              title="Upload custom .onnx model"
              onPointerDown={(e) => e.stopPropagation()}
              onClick={() => onnxInputRef.current?.click()}
              className="text-[#8B949E] hover:text-cyan-300 cursor-pointer shrink-0"
            >
              <Upload className="w-3 h-3" />
            </button>
          </div>
          <div className="px-2.5 py-2 flex items-center justify-between text-[11px] font-mono text-[#8B949E]">
            <span>
              {model.paramsMillions}M · {model.totalNodes} ops
            </span>
            <span className="flex items-center gap-1.5 text-[#C9D1D9]">
              Out
              <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block" />
            </span>
          </div>
        </div>

        {/* Node 2: Calib Dataset */}
        <div
          style={{
            transform: `translate(${positions.calib.x}px, ${positions.calib.y}px)`,
            width: NODE_WIDTH,
          }}
          onPointerDown={(e) => handlePointerDown(e, 'calib')}
          className={`absolute top-0 left-0 rounded-lg bg-[#14171D] border transition-colors cursor-grab active:cursor-grabbing ${
            selectedNode === 'calib'
              ? 'border-cyan-400 shadow-[0_0_0_1px_rgba(6,182,212,0.3)]'
              : 'border-[#262A34] hover:border-[#3A4150]'
          }`}
        >
          <div className="px-2.5 py-2 border-b border-[#262A34] flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <Database className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
              <span className="text-xs font-medium text-[#E6EDF3] truncate">
                {calibDataset.isCustom ? 'Custom Calib' : 'Calib Dataset'}
              </span>
            </div>
            <button
              type="button"
              title="Select calibration images"
              onPointerDown={(e) => e.stopPropagation()}
              onClick={() => calibInputRef.current?.click()}
              className="text-[#8B949E] hover:text-cyan-300 cursor-pointer shrink-0"
            >
              <ImagePlus className="w-3 h-3" />
            </button>
          </div>
          <div className="px-2.5 py-2 flex items-center justify-between text-[11px] font-mono text-[#8B949E]">
            <span>{calibDataset.sampleCount} imgs</span>
            <span className="flex items-center gap-1.5 text-[#C9D1D9]">
              Output
              <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block" />
            </span>
          </div>
        </div>

        {/* Node 3: TPU-MLIR */}
        <div
          style={{
            transform: `translate(${positions.mlir.x}px, ${positions.mlir.y}px)`,
            width: NODE_WIDTH,
          }}
          onPointerDown={(e) => handlePointerDown(e, 'mlir')}
          className={`absolute top-0 left-0 rounded-lg bg-[#14171D] border transition-colors cursor-grab active:cursor-grabbing ${
            selectedNode === 'mlir'
              ? 'border-cyan-400 shadow-[0_0_0_1px_rgba(6,182,212,0.3)]'
              : 'border-[#262A34] hover:border-[#3A4150]'
          }`}
        >
          <div className="px-2.5 py-2 border-b border-[#262A34] flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <span className="text-xs font-medium text-[#E6EDF3]">
              {mlirTitle}
            </span>
          </div>
          <div className="px-2.5 py-2 space-y-1 text-[11px] font-mono">
            <div className="flex items-center justify-between text-[#C9D1D9]">
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block" />
                Input
              </span>
              <span className="flex items-center gap-1.5">
                Out
                <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block" />
              </span>
            </div>
            <div className="flex items-center justify-between text-[#8B949E]">
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-cyan-400 inline-block" />
                Calib
              </span>
              <span className="text-[10px]">--chip {board.chipFlag}</span>
            </div>
          </div>
        </div>

        {/* Node 4: Approval Gate */}
        <div
          style={{
            transform: `translate(${positions.gate.x}px, ${positions.gate.y}px)`,
            width: NODE_WIDTH,
          }}
          onPointerDown={(e) => handlePointerDown(e, 'gate')}
          className={`absolute top-0 left-0 rounded-lg bg-[#14171D] border transition-colors cursor-grab active:cursor-grabbing ${
            selectedNode === 'gate'
              ? 'border-emerald-400 shadow-[0_0_0_1px_rgba(16,185,129,0.3)]'
              : isGateApproved
              ? 'border-emerald-500/40'
              : 'border-amber-500/40'
          }`}
        >
          <div className="px-2.5 py-2 border-b border-[#262A34] flex items-center justify-between">
            <div className="flex items-center gap-1.5">
              <ShieldCheck
                className={`w-3.5 h-3.5 ${
                  isGateApproved ? 'text-emerald-400' : 'text-amber-400'
                }`}
              />
              <span className="text-xs font-medium text-[#E6EDF3]">
                Approval Gate
              </span>
            </div>
          </div>
          <div className="px-2.5 py-2 space-y-1.5 text-[11px] font-mono">
            <div className="flex items-center justify-between text-[#C9D1D9]">
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block" />
                Input
              </span>
              <span className="flex items-center gap-1.5">
                Out
                <span
                  className={`w-2 h-2 rounded-full inline-block ${
                    isGateApproved ? 'bg-emerald-400' : 'bg-amber-400'
                  }`}
                />
              </span>
            </div>
            <button
              type="button"
              onPointerDown={(e) => e.stopPropagation()}
              onClick={() => onToggleGateApproved(!isGateApproved)}
              className={`w-full py-1 px-2 rounded text-[11px] font-sans font-medium flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
                isGateApproved
                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/25'
                  : 'bg-amber-500/15 text-amber-300 border border-amber-500/40 hover:bg-amber-500/25'
              }`}
            >
              <CheckCircle2 className="w-3 h-3" />
              <span>{isGateApproved ? 'Approved' : 'Approve Gate'}</span>
            </button>
          </div>
        </div>

        {/* Node 5: Target Deploy */}
        <div
          style={{
            transform: `translate(${positions.deploy.x}px, ${positions.deploy.y}px)`,
            width: NODE_WIDTH,
          }}
          onPointerDown={(e) => handlePointerDown(e, 'deploy')}
          className={`absolute top-0 left-0 rounded-lg bg-[#14171D] border transition-colors cursor-grab active:cursor-grabbing ${
            selectedNode === 'deploy'
              ? 'border-cyan-400 shadow-[0_0_0_1px_rgba(6,182,212,0.45)]'
              : 'border-cyan-500/35 hover:border-cyan-400/60'
          }`}
        >
          <div className="px-2.5 py-2 border-b border-[#262A34] flex items-center gap-2">
            <Rocket className="w-3.5 h-3.5 text-cyan-400" />
            <span className="text-xs font-medium text-[#E6EDF3] truncate">
              {board.id === 'recamera' ? 'reCamera Deploy' : 'Duo S Deploy'}
            </span>
          </div>
          <div className="px-2.5 py-2 space-y-1 text-[11px] font-mono">
            <div className="flex items-center justify-between text-[#C9D1D9]">
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-cyan-400 inline-block" />
                Input
              </span>
              <span className="text-emerald-400">{telemetry.fps} FPS</span>
            </div>
            <div className="text-[10px] text-[#8B949E] truncate">
              {board.soc} · {telemetry.totalUsedMB}/{board.ramMB} MB
            </div>
          </div>
        </div>
      </div>

      {/* Selected Node Inspector Strip */}
      <div className="mx-3 mb-2.5 px-3 py-2 rounded-md bg-[#14171D]/95 border border-[#262A34] flex flex-wrap items-center justify-between gap-2 text-xs z-20">
        <div className="flex flex-wrap items-center gap-2 text-[#C9D1D9]">
          <Sliders className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          <span className="font-medium">
            Node:{' '}
            <span className="font-mono text-emerald-400">{selectedNode}</span>
          </span>
          <span className="text-[#566070]">|</span>

          {selectedNode === 'onnx' && (
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <select
                value={model.isUploaded ? 'custom' : model.id}
                onChange={(e) => {
                  if (e.target.value !== 'custom') {
                    onSelectPresetModel(e.target.value);
                  }
                }}
                className="bg-[#0B0D10] border border-[#262A34] rounded px-2 py-0.5 text-[11px] text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
              >
                {Object.values(PRESET_MODELS).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.fileName} ({p.paramsMillions}M)
                  </option>
                ))}
                {model.isUploaded && (
                  <option value="custom">
                    {model.fileName} ({model.paramsMillions}M uploaded)
                  </option>
                )}
              </select>
              <span className="text-[#8B949E]">
                Opset {model.opsetVersion} · {model.fileSizeMB}MB ·{' '}
                {model.totalNodes} nodes
              </span>
              <button
                type="button"
                onClick={() => onnxInputRef.current?.click()}
                className="px-2 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-cyan-300 flex items-center gap-1 cursor-pointer"
              >
                <Upload className="w-3 h-3" />
                Upload .onnx
              </button>
              <button
                type="button"
                disabled={isFetchingOnnx}
                onClick={onLoadRemoteOnnx}
                className="px-2 py-0.5 rounded bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-emerald-300 flex items-center gap-1 cursor-pointer disabled:opacity-60"
              >
                {isFetchingOnnx ? 'Fetching 13MB...' : 'Fetch Kalray yolov8n'}
              </button>
            </div>
          )}

          {selectedNode === 'calib' && (
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <span className="text-[#8B949E]">
                Mean RGB ({calibDataset.meanRgb.map((v) => v.toFixed(0)).join(',')}) · Samples:
              </span>
              {[50, 100, 200, 500].map((num) => (
                <button
                  key={num}
                  type="button"
                  onClick={() => onChangeConfig({ calibSamples: num })}
                  className={`px-2 py-0.5 rounded border cursor-pointer ${
                    calibDataset.sampleCount === num && !calibDataset.isCustom
                      ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                      : 'bg-[#0B0D10] border-[#262A34] text-[#8B949E] hover:text-white'
                  }`}
                >
                  {num}
                </button>
              ))}
              <button
                type="button"
                onClick={() => calibInputRef.current?.click()}
                className="px-2 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-cyan-300 flex items-center gap-1 cursor-pointer"
              >
                <ImagePlus className="w-3 h-3" />
                Load Images ({calibDataset.imageNames.length})
              </button>
            </div>
          )}

          {selectedNode === 'mlir' && (
            <span className="font-mono text-[11px] text-[#8B949E]">
              {config.quantMode} • {config.calibMethod}
              {config.channelPruning > 0
                ? ` • Pre-ONNX Prune ${config.channelPruning}% (Est.)`
                : ''}{' '}
              • Fusion Plan {config.opFusion}
            </span>
          )}

          {selectedNode === 'gate' && (
            <span className="font-mono text-[11px] text-[#8B949E]">
              {isGateApproved
                ? 'Gate signed off — TPU-MLIR export unlocked.'
                : 'Pending verification — review mAP & SRAM budget and click Approve Gate.'}
            </span>
          )}

          {selectedNode === 'deploy' && (
            <span className="font-mono text-[11px] text-[#8B949E]">
              Target {board.name} ({board.soc}) • /mnt/data/{model.modelName}_
              {board.chipFlag}.cvimodel
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {selectedNode === 'gate' && (
            <button
              type="button"
              onClick={() => onToggleGateApproved(!isGateApproved)}
              className={`px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer ${
                isGateApproved
                  ? 'bg-[#1F242E] text-[#C9D1D9] hover:bg-[#2A303C]'
                  : 'bg-emerald-600 text-white hover:bg-emerald-500'
              }`}
            >
              {isGateApproved ? 'Revoke Sign-off' : 'Approve & Unlock Export'}
            </button>
          )}
          <button
            type="button"
            onClick={onRunPipeline}
            className="px-2.5 py-1 rounded bg-[#1B2028] border border-[#262A34] hover:border-emerald-500/50 text-[11px] text-[#E6EDF3] cursor-pointer"
          >
            Compile Graph
          </button>
        </div>
      </div>
    </div>
  );
};
