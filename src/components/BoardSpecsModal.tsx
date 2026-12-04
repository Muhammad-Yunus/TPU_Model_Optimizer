import React from 'react';
import { X, Cpu, Check } from 'lucide-react';
import { BOARDS } from '../engine/mlirSimulation';
import type { BoardId } from '../types/optimizer';

interface BoardSpecsModalProps {
  open: boolean;
  onClose: () => void;
  selectedBoardId: BoardId;
  onSelectBoard: (id: BoardId) => void;
}

export const BoardSpecsModal: React.FC<BoardSpecsModalProps> = ({
  open,
  onClose,
  selectedBoardId,
  onSelectBoard,
}) => {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4">
      <div className="w-full max-w-2xl rounded-lg bg-[#14171D] border border-[#262A34] shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-[#262A34] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-[#E6EDF3]">
              Sophon SG200X Target Hardware &amp; TPU-MLIR Reference
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-[#8B949E] hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4 text-xs">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {(['duos', 'recamera'] as BoardId[]).map((id) => {
              const b = BOARDS[id];
              const active = selectedBoardId === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => {
                    onSelectBoard(id);
                    onClose();
                  }}
                  className={`p-3.5 rounded-lg border text-left transition-colors cursor-pointer ${
                    active
                      ? 'bg-emerald-500/10 border-emerald-500/50'
                      : 'bg-[#0E1116] border-[#262A34] hover:border-[#3A4150]'
                  }`}
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-sm font-semibold text-[#E6EDF3]">
                      {b.name}
                    </span>
                    {active && <Check className="w-4 h-4 text-emerald-400" />}
                  </div>
                  <div className="space-y-1 font-mono text-[11px] text-[#8B949E]">
                    <div>SoC: {b.soc} (--chip {b.chipFlag})</div>
                    <div>NPU: {b.npuTops} INT8 / BF16</div>
                    <div>System RAM: {b.ramMB} MB</div>
                    <div>Default ION Heap: {b.defaultIonMB} MB</div>
                    <div>CPU: {b.cpuArch}</div>
                    <div>MIPI Sensor: {b.defaultSensor}</div>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="rounded-md bg-[#0B0D10] border border-[#262A34] p-3 font-mono text-[11px] text-[#C9D1D9] space-y-1">
            <div className="text-emerald-400 font-semibold">
              TPU-MLIR Compilation Flow (Sophon SG2000 / SG2002)
            </div>
            <div>1. model_transform.py --model_def yolov8n.onnx --mlir yolov8n.mlir</div>
            <div>2. run_calibration.py yolov8n.mlir --dataset ./calib --calib_method KLD</div>
            <div>3. model_deploy.py --mlir yolov8n.mlir --chip cv181x --quantize INT8 --quantize_table qtable.txt</div>
          </div>
        </div>
      </div>
    </div>
  );
};
