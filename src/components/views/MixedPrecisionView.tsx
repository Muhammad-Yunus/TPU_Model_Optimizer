import React, { useEffect, useState } from 'react';
import {
  Sparkles,
  RefreshCw,
  Download,
  FileText,
  Check,
  Edit3,
  Eye,
} from 'lucide-react';
import {
  generateQTableText,
  parseQTableOverrides,
} from '../../engine/mlirSimulation';
import type {
  BoardSpec,
  LayerEntry,
  LayerPrecision,
  MlirConfig,
  ModelMetadata,
} from '../../types/optimizer';

interface MixedPrecisionViewProps {
  board: BoardSpec;
  model: ModelMetadata;
  config: MlirConfig;
  layers: LayerEntry[];
  selectedLayerId: string | null;
  onSelectLayer: (id: string) => void;
  onChangeLayerPrecision: (layerId: string, precision: LayerPrecision) => void;
  onApplyQTableLayers: (nextLayers: LayerEntry[], infoMsg: string) => void;
  onAutoPromoteLowSqnr: () => void;
  onSyncGraph: () => void;
}

export const MixedPrecisionView: React.FC<MixedPrecisionViewProps> = ({
  board,
  model,
  config,
  layers,
  selectedLayerId,
  onSelectLayer,
  onChangeLayerPrecision,
  onApplyQTableLayers,
  onAutoPromoteLowSqnr,
  onSyncGraph,
}) => {
  const [editMode, setEditMode] = useState(false);
  const generatedText = generateQTableText(board, config, layers, model);
  const [draftText, setDraftText] = useState(generatedText);
  const [syncedNotice, setSyncedNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!editMode) {
      setDraftText(generatedText);
    }
  }, [generatedText, editMode]);

  const qtableFilename = `qtable_${board.soc.toLowerCase()}.txt`;
  const lowSqnrCount = layers.filter(
    (l) => l.baseSqnrDb < 20 && l.precision === 'INT8'
  ).length;

  const handleApplyAndSync = () => {
    if (editMode) {
      const { updatedLayers, matchedCount, unknownEntries } =
        parseQTableOverrides(draftText, layers);
      const warnText =
        unknownEntries.length > 0
          ? `Ignored unknown: ${unknownEntries.join(', ')}`
          : `Applied ${matchedCount} override(s)`;
      onApplyQTableLayers(updatedLayers, warnText);
      setEditMode(false);
      setSyncedNotice(warnText);
    } else {
      onSyncGraph();
      setSyncedNotice('Synced to Inspector');
    }
    setTimeout(() => setSyncedNotice(null), 2200);
  };

  const handleDownloadQtable = () => {
    const content = editMode ? draftText : generatedText;
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = qtableFilename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="p-3.5 h-full flex flex-col gap-3 overflow-hidden bg-[#0B0D10]">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3 flex-1 min-h-0">
        {/* Left: Layer Precision Matrix */}
        <div className="xl:col-span-7 rounded-lg bg-[#14171D] border border-[#262A34] flex flex-col min-h-0">
          <div className="px-3.5 py-2.5 border-b border-[#262A34] flex flex-wrap items-center justify-between gap-2 shrink-0">
            <div>
              <h2 className="text-xs font-semibold text-[#E6EDF3]">
                Layer Precision Matrix ({model.fileName})
              </h2>
              <p className="text-[11px] text-[#8B949E]">
                Per-layer SQNR sensitivity &amp; mixed-precision overrides
              </p>
            </div>
            <button
              type="button"
              onClick={onAutoPromoteLowSqnr}
              className={`px-2.5 py-1.5 rounded border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
                lowSqnrCount > 0
                  ? 'bg-cyan-500/15 border-cyan-500/45 text-cyan-300 hover:bg-cyan-500/25'
                  : 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300 hover:bg-emerald-500/25'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>
                {lowSqnrCount > 0
                  ? `Auto-promote layers < 20 dB to BF16 (${lowSqnrCount})`
                  : 'All < 20 dB layers promoted to BF16'}
              </span>
            </button>
          </div>

          <div className="flex-1 overflow-auto">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-[#171B22] border-b border-[#262A34] text-[11px] font-medium text-[#8B949E] z-10">
                <tr>
                  <th className="py-2 px-3">Layer ID</th>
                  <th className="py-2 px-2">Operator</th>
                  <th className="py-2 px-2 text-right">Cosine Sim.</th>
                  <th className="py-2 px-2 text-right">SQNR (dB)</th>
                  <th className="py-2 px-2 text-right">SRAM Size</th>
                  <th className="py-2 px-3 text-right">Precision Override</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#262A34]/70 text-xs font-mono">
                {layers.map((layer) => {
                  const isLowSqnr = layer.sqnrDb < 20;
                  const isBf16 = layer.precision === 'BF16';
                  const isSelected = selectedLayerId === layer.id;

                  return (
                    <tr
                      key={layer.id}
                      onClick={() => onSelectLayer(layer.id)}
                      className={`transition-colors cursor-pointer ${
                        isSelected
                          ? 'bg-cyan-500/12'
                          : isLowSqnr
                          ? 'bg-amber-500/8 hover:bg-amber-500/12'
                          : isBf16
                          ? 'bg-emerald-500/5 hover:bg-[#1A1F28]'
                          : 'hover:bg-[#191D25]'
                      }`}
                    >
                      <td className="py-2 px-3 text-[#E6EDF3] whitespace-nowrap">
                        {layer.id}
                      </td>
                      <td className="py-2 px-2 text-[#8B949E] whitespace-nowrap font-sans">
                        {layer.operator}
                      </td>
                      <td className="py-2 px-2 text-right tabular-nums text-[#C9D1D9]">
                        {layer.cosineSim.toFixed(4)}
                      </td>
                      <td className="py-2 px-2 text-right tabular-nums">
                        <span
                          className={`px-1.5 py-0.5 rounded ${
                            isLowSqnr
                              ? 'bg-amber-500/20 text-amber-300 font-semibold'
                              : layer.sqnrDb >= 30
                              ? 'text-emerald-400'
                              : 'text-[#E6EDF3]'
                          }`}
                        >
                          {layer.sqnrDb.toFixed(1)} dB
                        </span>
                      </td>
                      <td className="py-2 px-2 text-right tabular-nums text-[#C9D1D9]">
                        {layer.sramKB} KB
                      </td>
                      <td
                        className="py-1.5 px-3 text-right"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <select
                          value={layer.precision}
                          disabled={config.quantMode === 'BF16'}
                          onChange={(e) =>
                            onChangeLayerPrecision(
                              layer.id,
                              e.target.value as LayerPrecision
                            )
                          }
                          className={`px-2 py-1 rounded border text-xs font-mono focus:outline-none cursor-pointer disabled:opacity-60 ${
                            layer.precision === 'BF16'
                              ? 'bg-amber-500/15 border-amber-500/45 text-amber-300'
                              : layer.precision === 'CPU'
                              ? 'bg-cyan-500/15 border-cyan-500/45 text-cyan-300'
                              : 'bg-[#171B22] border-[#2E3440] text-[#E6EDF3]'
                          }`}
                        >
                          <option value="INT8">INT8</option>
                          <option value="BF16">BF16</option>
                          <option value="CPU">CPU</option>
                        </select>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Right: Editable & Live Syncing TPU-MLIR QTable */}
        <div className="xl:col-span-5 rounded-lg bg-[#14171D] border border-[#262A34] flex flex-col min-h-0">
          <div className="px-3.5 py-2.5 border-b border-[#262A34] flex flex-wrap items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <FileText className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
              <span className="text-xs font-mono font-medium text-[#E6EDF3] truncate">
                {qtableFilename}
              </span>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => {
                  if (!editMode) setDraftText(generatedText);
                  setEditMode((v) => !v);
                }}
                className={`px-2 py-1 rounded border text-[11px] flex items-center gap-1 cursor-pointer ${
                  editMode
                    ? 'bg-amber-500/15 border-amber-500/40 text-amber-300'
                    : 'bg-[#1B2028] hover:bg-[#232934] border-[#2E3440] text-[#E6EDF3]'
                }`}
              >
                {editMode ? (
                  <>
                    <Eye className="w-3 h-3" />
                    <span>Cancel Edit</span>
                  </>
                ) : (
                  <>
                    <Edit3 className="w-3 h-3" />
                    <span>Edit Text</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={handleApplyAndSync}
                className="px-2 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-[11px] text-emerald-300 flex items-center gap-1 cursor-pointer"
              >
                {syncedNotice ? (
                  <>
                    <Check className="w-3 h-3" />
                    <span>{syncedNotice}</span>
                  </>
                ) : (
                  <>
                    <RefreshCw className="w-3 h-3" />
                    <span>{editMode ? 'Apply QTable' : 'Sync Graph'}</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={handleDownloadQtable}
                className="px-2 py-1 rounded bg-[#1B2028] hover:bg-[#232934] border border-[#2E3440] text-[11px] text-[#E6EDF3] flex items-center gap-1 cursor-pointer"
              >
                <Download className="w-3 h-3" />
                <span>Save</span>
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-auto p-3.5 bg-[#0E1116]">
            {editMode ? (
              <textarea
                value={draftText}
                onChange={(e) => setDraftText(e.target.value)}
                spellCheck={false}
                className="w-full h-full min-h-[220px] bg-[#0B0D10] border border-[#2E3440] rounded p-2.5 text-xs font-mono leading-relaxed text-[#E6EDF3] focus:outline-none focus:border-emerald-500 resize-none"
              />
            ) : (
              <pre className="text-xs font-mono leading-relaxed text-[#C9D1D9] whitespace-pre">
                {generatedText.split('\n').map((line, idx) => {
                  const isComment = line.trim().startsWith('#');
                  const hasBf16 = line.includes('BF16');
                  const hasCpu = line.includes('CPU');
                  return (
                    <div key={idx} className="flex">
                      <span className="w-7 text-[#485160] select-none text-right pr-3">
                        {idx + 1}
                      </span>
                      <span
                        className={
                          isComment
                            ? 'text-[#6E7681]'
                            : hasBf16
                            ? 'text-amber-300'
                            : hasCpu
                            ? 'text-cyan-300'
                            : 'text-emerald-300'
                        }
                      >
                        {line}
                      </span>
                    </div>
                  );
                })}
              </pre>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
