import React, { useMemo, useState } from 'react';
import { ArrowDown, Cpu, Layers, Search } from 'lucide-react';
import { getModelArtifactName } from '../../engine/mlirSimulation';
import type {
  BoardSpec,
  LayerEntry,
  LayerPrecision,
  MlirConfig,
  ModelMetadata,
  OnnxGraphNode,
  TelemetrySnapshot,
} from '../../types/optimizer';

interface ModelInspectorViewProps {
  board: BoardSpec;
  model: ModelMetadata;
  config: MlirConfig;
  layers: LayerEntry[];
  telemetry: TelemetrySnapshot;
  onChangeLayerPrecision: (layerId: string, precision: LayerPrecision) => void;
}

type InspectedNodeId = 'conv_fused' | 'c2f_pruned' | 'detect_head';
type InspectorSubMode = 'compare' | 'full_graph';

export const ModelInspectorView: React.FC<ModelInspectorViewProps> = ({
  board,
  model,
  config,
  layers,
  telemetry,
  onChangeLayerPrecision,
}) => {
  const [subMode, setSubMode] = useState<InspectorSubMode>('compare');
  const [selectedRightNode, setSelectedRightNode] =
    useState<InspectedNodeId>('conv_fused');
  const [opFilter, setOpFilter] = useState<string>('ALL');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedGraphIndex, setSelectedGraphIndex] = useState<number>(0);

  const [resW, resH] = config.inputResolution.split('x').map(Number);
  const halfW = Math.round(resW / 2);
  const halfH = Math.round(resH / 2);

  const firstConv = layers[0];
  const c2fLayer = layers[1] ?? layers[0];
  const detectLayer =
    layers.find((l) => l.id.includes('dfl') || l.operator.includes('Head')) ??
    layers[layers.length - 1];

  const isDetectMixed =
    detectLayer.precision === 'BF16' || config.quantMode === 'BF16';
  const modelFilename = getModelArtifactName(board, config, layers, model);

  const graphNodes = model.graphNodes ?? [];
  const hasRealGraph = graphNodes.length > 0;

  const opSummaryEntries = useMemo(() => {
    if (!model.opCounts) return [];
    return Object.entries(model.opCounts).sort((a, b) => b[1] - a[1]);
  }, [model.opCounts]);

  const filteredGraphNodes = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return graphNodes.filter((n) => {
      if (opFilter !== 'ALL' && n.opType !== opFilter) return false;
      if (!q) return true;
      return (
        n.id.toLowerCase().includes(q) || n.opType.toLowerCase().includes(q)
      );
    });
  }, [graphNodes, opFilter, searchQuery]);

  const selectedGraphNode: OnnxGraphNode | null = useMemo(() => {
    if (!hasRealGraph) return null;
    return (
      graphNodes.find((n) => n.index === selectedGraphIndex) ?? graphNodes[0]
    );
  }, [graphNodes, hasRealGraph, selectedGraphIndex]);

  const beforePreviewNodes = useMemo(() => {
    if (!hasRealGraph) return null;
    const head = graphNodes.slice(0, 3);
    const tail = graphNodes.slice(-2);
    return {
      head,
      tail,
      skippedCount: Math.max(0, graphNodes.length - head.length - tail.length),
    };
  }, [graphNodes, hasRealGraph]);

  const activeTensorMeta =
    selectedRightNode === 'conv_fused'
      ? {
          name:
            config.opFusion === 'Disabled'
              ? 'Conv2d (Unfused • INT8)'
              : `${config.opFusion} (Fused • INT8)`,
          scale: firstConv.scale,
          zeroPoint: firstConv.zeroPoint,
          sramKB: firstConv.sramKB,
          precision: firstConv.precision,
        }
      : selectedRightNode === 'c2f_pruned'
      ? {
          name: `C2f_0 (Pruned ${config.channelPruning}% • ${c2fLayer.precision})`,
          scale: c2fLayer.scale,
          zeroPoint: c2fLayer.zeroPoint,
          sramKB: c2fLayer.sramKB,
          precision: c2fLayer.precision,
        }
      : {
          name: `Detect Head (${isDetectMixed ? 'BF16 Mixed' : 'INT8'})`,
          scale: detectLayer.scale,
          zeroPoint: detectLayer.zeroPoint,
          sramKB: detectLayer.sramKB,
          precision: detectLayer.precision,
        };

  return (
    <div className="p-3.5 h-full flex flex-col gap-3 overflow-y-auto bg-[#0B0D10]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-medium text-[#C9D1D9]">
          <Layers className="w-3.5 h-3.5 text-cyan-400" />
          <span>Internal Model Structure Inspector</span>
          {hasRealGraph && (
            <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/35 text-[10px] font-mono text-emerald-300">
              Parsed {graphNodes.length} Real ONNX Ops
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div className="flex items-center bg-[#14171D] border border-[#262A34] rounded p-0.5 text-[11px] font-mono">
            <button
              type="button"
              onClick={() => setSubMode('compare')}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                subMode === 'compare'
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'text-[#8B949E] hover:text-white'
              }`}
            >
              Before vs After
            </button>
            <button
              type="button"
              onClick={() => setSubMode('full_graph')}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                subMode === 'full_graph'
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'text-[#8B949E] hover:text-white'
              }`}
            >
              {hasRealGraph
                ? `Full ONNX Graph (${graphNodes.length})`
                : 'Op Breakdown (Preset)'}
            </button>
          </div>
        </div>
      </div>

      {subMode === 'full_graph' ? (
        hasRealGraph ? (
          <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3">
            {/* Left: Searchable Real Node List */}
            <div className="lg:col-span-7 rounded-lg bg-[#14171D] border border-[#262A34] flex flex-col min-h-0 overflow-hidden">
              <div className="p-2.5 border-b border-[#262A34] flex flex-wrap items-center gap-2">
                <div className="relative flex-1 min-w-[160px]">
                  <Search className="w-3.5 h-3.5 text-[#8B949E] absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter node name or opType (e.g. cv3, Sigmoid)..."
                    className="w-full bg-[#0B0D10] border border-[#262A34] rounded pl-7 pr-2 py-1 text-[11px] font-mono text-[#E6EDF3] placeholder-[#566070] focus:outline-none focus:border-cyan-500"
                  />
                </div>
                <select
                  value={opFilter}
                  onChange={(e) => setOpFilter(e.target.value)}
                  className="bg-[#0B0D10] border border-[#262A34] rounded px-2 py-1 text-[11px] font-mono text-[#E6EDF3] focus:outline-none cursor-pointer"
                >
                  <option value="ALL">All Ops ({graphNodes.length})</option>
                  {opSummaryEntries.map(([op, count]) => (
                    <option key={op} value={op}>
                      {op} ({count})
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex-1 overflow-y-auto divide-y divide-[#1D222B]">
                {filteredGraphNodes.map((node) => {
                  const isSelected = selectedGraphNode?.index === node.index;
                  return (
                    <button
                      key={`${node.index}-${node.id}`}
                      type="button"
                      onClick={() => setSelectedGraphIndex(node.index)}
                      className={`w-full px-3 py-1.5 text-left flex items-center justify-between gap-2 font-mono text-[11px] transition-colors cursor-pointer ${
                        isSelected
                          ? 'bg-cyan-500/15 text-[#E6EDF3]'
                          : 'hover:bg-[#191E26] text-[#C9D1D9]'
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="text-[10px] text-[#566070] w-7 shrink-0">
                          #{node.index}
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold shrink-0 ${
                            node.opType === 'Conv'
                              ? 'bg-cyan-500/20 text-cyan-300'
                              : node.opType === 'Sigmoid' || node.opType === 'Mul'
                              ? 'bg-amber-500/20 text-amber-300'
                              : 'bg-[#232834] text-[#9BA3B0]'
                          }`}
                        >
                          {node.opType}
                        </span>
                        <span className="truncate">{node.id}</span>
                      </div>
                      <div className="flex items-center gap-2 shrink-0 text-[10px] text-[#8B949E]">
                        {node.weightDims && (
                          <span>[{node.weightDims.join('×')}]</span>
                        )}
                        {typeof node.sqnrDb === 'number' && (
                          <span
                            className={
                              node.sqnrDb < 20
                                ? 'text-amber-300'
                                : 'text-emerald-400'
                            }
                          >
                            {node.sqnrDb}dB
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Right: Selected Real Node Detail + TPU-MLIR Mapping */}
            <div className="lg:col-span-5 rounded-lg bg-[#14171D] border border-[#262A34] p-3.5 flex flex-col gap-3 overflow-y-auto">
              {selectedGraphNode && (
                <>
                  <div>
                    <div className="text-[10px] font-mono uppercase tracking-wider text-[#8B949E]">
                      ONNX Node #{selectedGraphNode.index}
                    </div>
                    <div className="text-xs font-mono font-semibold text-[#E6EDF3] mt-0.5 break-all">
                      {selectedGraphNode.id}
                    </div>
                    <div className="mt-1.5 flex flex-wrap gap-1.5 text-[10px] font-mono">
                      <span className="px-2 py-0.5 rounded bg-cyan-500/15 border border-cyan-500/40 text-cyan-300">
                        op_type: {selectedGraphNode.opType}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/40 text-emerald-300">
                        cv181x:{' '}
                        {selectedGraphNode.opType === 'Conv'
                          ? `tpu.Conv2D (${config.quantMode === 'BF16' ? 'BF16' : 'INT8'})`
                          : selectedGraphNode.opType === 'Sigmoid' ||
                            selectedGraphNode.opType === 'Mul'
                          ? config.opFusion === 'Disabled'
                            ? `tpu.${selectedGraphNode.opType} (LUT)`
                            : 'Fused SiLU / LUT'
                          : `tpu.${selectedGraphNode.opType}`}
                      </span>
                    </div>
                  </div>

                  {selectedGraphNode.weightDims && (
                    <div className="rounded bg-[#0B0D10] border border-[#262A34] p-2.5 text-[11px] font-mono space-y-1">
                      <div className="text-[#8B949E] text-[10px]">
                        Initializer Weight &amp; INT8 Tensor Stats
                      </div>
                      <div className="text-[#E6EDF3]">
                        Weight Shape: [{selectedGraphNode.weightDims.join(', ')}]
                      </div>
                      {typeof selectedGraphNode.scale === 'number' && (
                        <div className="flex flex-wrap gap-3 text-[#C9D1D9]">
                          <span>Scale: {selectedGraphNode.scale}</span>
                          <span>ZP: {selectedGraphNode.zeroPoint}</span>
                          <span className="text-emerald-400">
                            SQNR: {selectedGraphNode.sqnrDb} dB
                          </span>
                        </div>
                      )}
                    </div>
                  )}

                  <div className="rounded bg-[#0B0D10] border border-[#262A34] p-2.5 text-[11px] font-mono space-y-1.5">
                    <div className="text-[#8B949E] text-[10px]">
                      Inputs ({selectedGraphNode.inputs.length})
                    </div>
                    {selectedGraphNode.inputs.map((inp, idx) => (
                      <div
                        key={idx}
                        className="text-[#C9D1D9] truncate bg-[#14171D] px-2 py-1 rounded border border-[#222733]"
                      >
                        [{idx}] {inp}
                      </div>
                    ))}
                    <div className="text-[#8B949E] text-[10px] pt-1">
                      Outputs ({selectedGraphNode.outputs.length})
                    </div>
                    {selectedGraphNode.outputs.map((out, idx) => (
                      <div
                        key={idx}
                        className="text-cyan-300 truncate bg-[#14171D] px-2 py-1 rounded border border-[#222733]"
                      >
                        [{idx}] {out}
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        ) : (
          <div className="flex-1 rounded-lg bg-[#14171D] border border-[#262A34] p-4 flex flex-col items-center justify-center text-center gap-2">
            <div className="text-xs font-medium text-[#E6EDF3]">
              Currently inspecting preset summary ({model.fileName})
            </div>
            <div className="text-[11px] font-mono text-[#8B949E] max-w-md">
              Upload a local <span className="text-cyan-300">.onnx</span> file
              or click <span className="text-emerald-300">Fetch Kalray yolov8n</span>{' '}
              in Flow Canvas to parse and inspect every real NodeProto, weight
              tensor dimension, and input/output edge.
            </div>
          </div>
        )
      ) : (
        /* Side-by-side Before vs After Comparison */
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 flex-1 min-h-0">
          {/* BEFORE Panel */}
          <div className="rounded-lg bg-[#14171D] border border-amber-500/35 p-3.5 flex flex-col">
            <div className="text-xs font-mono font-medium text-amber-300 mb-2 pb-2 border-b border-[#262A34] flex items-center justify-between gap-2">
              <span className="truncate">
                BEFORE: {model.fileName} (FP32 • {model.paramsMillions}M Params •{' '}
                {model.totalNodes} Ops)
              </span>
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/10 border border-amber-500/30 shrink-0">
                {hasRealGraph ? 'Real ONNX Nodes' : 'Preset Template'}
              </span>
            </div>

            {hasRealGraph && beforePreviewNodes ? (
              <div className="flex-1 flex flex-col items-center justify-center gap-1.5 py-1">
                {beforePreviewNodes.head.map((node, i) => (
                  <React.Fragment key={`head-${node.index}`}>
                    {i > 0 && (
                      <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedGraphIndex(node.index);
                        setSubMode('full_graph');
                      }}
                      className="w-72 rounded border border-[#2E3440] hover:border-cyan-500/50 bg-[#1A1E26] px-3 py-1.5 text-center cursor-pointer transition-colors"
                    >
                      <div className="text-xs font-mono text-[#E6EDF3] truncate">
                        #{node.index} {node.id}
                      </div>
                      <div className="text-[10px] font-mono text-[#8B949E]">
                        {node.opType}
                        {node.weightDims
                          ? ` • w:[${node.weightDims.join('×')}]`
                          : ''}{' '}
                        • FP32
                      </div>
                    </button>
                  </React.Fragment>
                ))}

                <button
                  type="button"
                  onClick={() => setSubMode('full_graph')}
                  className="my-0.5 px-2.5 py-1 rounded border border-dashed border-[#3B4252] hover:border-cyan-400 text-[10px] font-mono text-cyan-300 bg-[#0F1218] cursor-pointer"
                >
                  ··· +{beforePreviewNodes.skippedCount} real middle ops (Click
                  to inspect all {graphNodes.length}) ···
                </button>

                {beforePreviewNodes.tail.map((node, i) => (
                  <React.Fragment key={`tail-${node.index}`}>
                    {i > 0 && (
                      <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedGraphIndex(node.index);
                        setSubMode('full_graph');
                      }}
                      className="w-72 rounded border border-[#2E3440] hover:border-cyan-500/50 bg-[#1A1E26] px-3 py-1.5 text-center cursor-pointer transition-colors"
                    >
                      <div className="text-xs font-mono text-[#E6EDF3] truncate">
                        #{node.index} {node.id}
                      </div>
                      <div className="text-[10px] font-mono text-[#8B949E]">
                        {node.opType} • Output {node.outputs[0] ?? 'tensor'}
                      </div>
                    </button>
                  </React.Fragment>
                ))}
              </div>
            ) : (
              <div className="flex-1 flex flex-col items-center justify-center gap-1.5 py-1">
                <div className="w-64 rounded border border-[#2E3440] bg-[#1A1E26] px-3 py-2 text-center">
                  <div className="text-xs font-mono text-[#E6EDF3] truncate">
                    {firstConv.id} [1, 64, {halfW}, {halfH}]
                  </div>
                  <div className="text-[10px] font-mono text-[#8B949E]">FP32</div>
                </div>

                <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />

                <div className="w-56 rounded border border-[#2E3440] bg-[#1A1E26] px-3 py-1.5 text-center">
                  <span className="text-xs font-mono text-[#E6EDF3]">
                    BatchNorm2d (Template){' '}
                  </span>
                  <span className="text-[11px] font-mono text-[#8B949E]">
                    FP32
                  </span>
                </div>

                <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />

                <div className="w-56 rounded border border-[#2E3440] bg-[#1A1E26] px-3 py-1.5 text-center">
                  <span className="text-xs font-mono text-[#E6EDF3]">
                    {model.hasSiluOps ? 'SiLU Activation' : 'ReLU Activation'}
                  </span>
                </div>

                <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />

                <div className="w-56 rounded border border-[#2E3440] bg-[#1A1E26] px-3 py-1.5 text-center">
                  <span className="text-xs font-mono text-[#E6EDF3] truncate block">
                    {c2fLayer.id}
                  </span>
                </div>

                <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />

                <div className="w-56 rounded border border-[#2E3440] bg-[#1A1E26] px-3 py-1.5 text-center">
                  <span className="text-xs font-mono text-[#E6EDF3]">
                    {detectLayer.id}{' '}
                  </span>
                  <span className="text-[11px] font-mono text-[#8B949E]">
                    FP32
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* AFTER Panel (Target TPU-MLIR Compile Plan Preview) */}
          <div className="rounded-lg bg-[#14171D] border border-emerald-500/40 p-3.5 flex flex-col">
            <div className="text-xs font-mono font-medium text-emerald-400 mb-3 pb-2 border-b border-[#262A34] flex items-center justify-between gap-2">
              <span className="truncate">
                AFTER: {modelFilename} (
                {config.quantMode === 'BF16' ? 'BF16' : 'INT8/BF16'} • Est.{' '}
                {telemetry.modelFileSizeMB} MB)
              </span>
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 shrink-0">
                Compile Plan Preview
              </span>
            </div>

            <div className="flex-1 flex flex-col items-center justify-center gap-2 py-1">
              {/* Node 1: Fused Conv */}
              <button
                type="button"
                onClick={() => setSelectedRightNode('conv_fused')}
                className={`w-full max-w-[340px] rounded border px-3 py-2 flex items-center justify-between transition-colors cursor-pointer ${
                  selectedRightNode === 'conv_fused'
                    ? 'border-cyan-400 bg-cyan-500/10'
                    : 'border-cyan-500/40 bg-[#181D26] hover:border-cyan-400'
                }`}
              >
                <span className="text-xs font-mono text-[#E6EDF3] truncate mr-2">
                  {firstConv.id} (
                  {config.opFusion === 'Disabled'
                    ? 'Unfused'
                    : config.opFusion}{' '}
                  • {config.quantMode === 'BF16' ? 'BF16' : 'INT8'})
                </span>
                <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/40 text-[10px] font-mono font-semibold text-emerald-300 shrink-0">
                  {config.opFusion === 'Disabled' ? 'UNFUSED' : 'FUSE PLAN'}
                </span>
              </button>

              {selectedRightNode === 'conv_fused' && (
                <div className="w-full max-w-[340px] rounded border border-[#2E3440] bg-[#0F1218] px-3 py-1.5 text-[11px] font-mono text-[#C9D1D9] flex items-center justify-between">
                  <span>Scale: {activeTensorMeta.scale}</span>
                  <span>Zero-Point: {activeTensorMeta.zeroPoint}</span>
                  <span className="text-emerald-400">
                    Est. SRAM: {activeTensorMeta.sramKB} KB
                  </span>
                </div>
              )}

              <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />

              {/* Node 2: Backbone / Pre-ONNX Prune Target */}
              <button
                type="button"
                onClick={() => setSelectedRightNode('c2f_pruned')}
                className={`w-full max-w-[340px] rounded border px-3 py-2 flex items-center justify-between transition-colors cursor-pointer ${
                  selectedRightNode === 'c2f_pruned'
                    ? 'border-cyan-400 bg-cyan-500/10'
                    : 'border-[#2E3440] bg-[#181D26] hover:border-cyan-400/60'
                }`}
              >
                <span className="text-xs font-mono text-[#E6EDF3] truncate mr-2">
                  {c2fLayer.id} (
                  {config.channelPruning > 0
                    ? `Pre-ONNX Target -${config.channelPruning}% • `
                    : ''}
                  {c2fLayer.precision})
                </span>
                <span
                  className={`px-1.5 py-0.5 rounded border text-[10px] font-mono font-semibold shrink-0 ${
                    config.channelPruning > 0
                      ? 'bg-cyan-500/20 border-cyan-500/40 text-cyan-300'
                      : 'bg-[#232834] border-[#363E4E] text-[#9BA3B0]'
                  }`}
                >
                  {config.channelPruning > 0
                    ? 'EST PRUNE'
                    : c2fLayer.precision}
                </span>
              </button>

              {selectedRightNode === 'c2f_pruned' && (
                <div className="w-full max-w-[340px] rounded border border-[#2E3440] bg-[#0F1218] px-3 py-1.5 text-[11px] font-mono text-[#C9D1D9] flex items-center justify-between">
                  <span>Scale: {activeTensorMeta.scale}</span>
                  <span>Zero-Point: {activeTensorMeta.zeroPoint}</span>
                  <span className="text-cyan-400">
                    Est. SRAM: {activeTensorMeta.sramKB} KB
                  </span>
                </div>
              )}

              <ArrowDown className="w-3.5 h-3.5 text-[#566070]" />

              {/* Node 3: Detect Head */}
              <button
                type="button"
                onClick={() => setSelectedRightNode('detect_head')}
                className={`w-full max-w-[340px] rounded border px-3 py-2 flex items-center justify-between transition-colors cursor-pointer ${
                  selectedRightNode === 'detect_head'
                    ? 'border-amber-400 bg-amber-500/10'
                    : 'border-[#2E3440] bg-[#181D26] hover:border-amber-400/60'
                }`}
              >
                <span className="text-xs font-mono text-[#E6EDF3] truncate mr-2">
                  {detectLayer.id} (
                  {isDetectMixed ? 'BF16 Mixed' : 'INT8 Quant'})
                </span>
                <span
                  className={`px-1.5 py-0.5 rounded border text-[10px] font-mono font-semibold shrink-0 ${
                    isDetectMixed
                      ? 'bg-amber-500/20 border-amber-500/40 text-amber-300'
                      : 'bg-cyan-500/20 border-cyan-500/40 text-cyan-300'
                  }`}
                >
                  {isDetectMixed ? 'QTABLE BF16' : 'INT8'}
                </span>
              </button>

              {selectedRightNode === 'detect_head' && (
                <div className="w-full max-w-[340px] rounded border border-[#2E3440] bg-[#0F1218] px-3 py-2 text-[11px] font-mono text-[#C9D1D9] space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span>Scale: {activeTensorMeta.scale}</span>
                    <span>Zero-Point: {activeTensorMeta.zeroPoint}</span>
                    <span className="text-amber-300">
                      Est. SRAM: {activeTensorMeta.sramKB} KB
                    </span>
                  </div>
                  {config.quantMode !== 'BF16' && (
                    <div className="flex items-center justify-between pt-1 border-t border-[#262A34]">
                      <span className="text-[#8B949E] flex items-center gap-1">
                        <Cpu className="w-3 h-3 text-amber-400" />
                        Measured SQNR: {detectLayer.sqnrDb} dB
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          onChangeLayerPrecision(
                            detectLayer.id,
                            detectLayer.precision === 'BF16' ? 'INT8' : 'BF16'
                          )
                        }
                        className="px-2 py-0.5 rounded bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 text-amber-200 cursor-pointer"
                      >
                        {detectLayer.precision === 'BF16'
                          ? 'Switch to INT8'
                          : 'Promote Detect to BF16'}
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="pt-2 mt-1 border-t border-[#262A34]/70 text-[10px] font-mono text-[#8B949E] text-center">
              Scale/Zero-Point/SQNR are computed from real ONNX weights; binary{' '}
              <span className="text-emerald-400">.cvimodel</span> lowering runs
              via exported <span className="text-[#C9D1D9]">compile_tpumlir.sh</span> in{' '}
              <span className="text-[#C9D1D9]">sophgo/tpuc_dev</span> Docker.
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
