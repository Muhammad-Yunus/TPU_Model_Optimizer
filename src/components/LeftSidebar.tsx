import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Check,
  Cpu,
  Radio,
  Cable,
} from 'lucide-react';
import { BOARDS } from '../engine/mlirSimulation';
import type {
  BoardId,
  CalibMethod,
  CommConfig,
  InputResolution,
  MlirConfig,
  QuantMode,
} from '../types/optimizer';

interface LeftSidebarProps {
  boardId: BoardId;
  onSelectBoard: (id: BoardId) => void;
  config: MlirConfig;
  onChangeConfig: (patch: Partial<MlirConfig>) => void;
  comm: CommConfig;
  onChangeComm: (patch: Partial<CommConfig>) => void;
}

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  boardId,
  onSelectBoard,
  config,
  onChangeConfig,
  comm,
  onChangeComm,
}) => {
  const [hwOpen, setHwOpen] = useState(true);
  const [mlirOpen, setMlirOpen] = useState(true);
  const [commOpen, setCommOpen] = useState(true);

  return (
    <aside className="w-[248px] bg-[#11141A] border-r border-[#262A34] flex flex-col overflow-y-auto shrink-0 select-none">
      {/* Hardware Selector */}
      <div className="border-b border-[#262A34]">
        <button
          type="button"
          onClick={() => setHwOpen((v) => !v)}
          className="w-full px-3 py-2.5 flex items-center justify-between text-xs font-medium text-[#E6EDF3] hover:bg-[#161A22] cursor-pointer"
        >
          <span>Hardware Selector</span>
          {hwOpen ? (
            <ChevronDown className="w-3.5 h-3.5 text-[#8B949E]" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-[#8B949E]" />
          )}
        </button>

        {hwOpen && (
          <div className="px-3 pb-3 space-y-2">
            {(['duos', 'recamera'] as BoardId[]).map((id) => {
              const b = BOARDS[id];
              const selected = boardId === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onSelectBoard(id)}
                  className={`w-full px-2.5 py-2 rounded-md border text-left transition-colors flex items-center justify-between cursor-pointer ${
                    selected
                      ? 'bg-emerald-500/10 border-emerald-500/50 text-[#E6EDF3]'
                      : 'bg-[#14171D] border-[#262A34] text-[#8B949E] hover:border-[#384050] hover:text-[#E6EDF3]'
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <Cpu
                      className={`w-3.5 h-3.5 shrink-0 ${
                        selected ? 'text-emerald-400' : 'text-[#6E7681]'
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="text-xs font-medium truncate">
                        {b.name}
                      </div>
                      <div className="text-[10px] font-mono text-[#8B949E]">
                        {b.soc} · {b.ramMB}MB
                      </div>
                    </div>
                  </div>
                  {selected && (
                    <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  )}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* TPU-MLIR Parameters */}
      <div className="border-b border-[#262A34]">
        <button
          type="button"
          onClick={() => setMlirOpen((v) => !v)}
          className="w-full px-3 py-2.5 flex items-center justify-between text-xs font-medium text-[#E6EDF3] hover:bg-[#161A22] cursor-pointer"
        >
          <span>TPU-MLIR Parameters</span>
          {mlirOpen ? (
            <ChevronDown className="w-3.5 h-3.5 text-[#8B949E]" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-[#8B949E]" />
          )}
        </button>

        {mlirOpen && (
          <div className="px-3 pb-3.5 space-y-3">
            {/* Quantization Mode */}
            <div>
              <label className="block text-[11px] text-[#8B949E] mb-1">
                Quantization mode
              </label>
              <select
                value={config.quantMode}
                onChange={(e) =>
                  onChangeConfig({ quantMode: e.target.value as QuantMode })
                }
                className="w-full bg-[#171B22] border border-[#262A34] rounded px-2.5 py-1.5 text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
              >
                <option value="INT8 Asymmetric">INT8 Asymmetric</option>
                <option value="INT8 Symmetric">INT8 Symmetric</option>
                <option value="BF16">BF16</option>
                <option value="Mixed Precision">Mixed Precision</option>
              </select>
            </div>

            {/* Calibration Algorithm */}
            <div>
              <label className="block text-[11px] text-[#8B949E] mb-1">
                Calibration
              </label>
              <select
                value={config.calibMethod}
                onChange={(e) =>
                  onChangeConfig({ calibMethod: e.target.value as CalibMethod })
                }
                className="w-full bg-[#171B22] border border-[#262A34] rounded px-2.5 py-1.5 text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
              >
                <option value="KLD">KLD</option>
                <option value="EMA">EMA</option>
                <option value="MinMax">MinMax</option>
              </select>
            </div>

            {/* Pre-ONNX Channel Pruning (Analytical What-If) */}
            <div>
              <div className="flex items-center justify-between text-[11px] mb-1">
                <span
                  className="text-[#8B949E]"
                  title="Analytical RAM/FPS estimate only — TPU-MLIR does not prune ONNX channels; apply pruning in PyTorch before ONNX export."
                >
                  Pre-ONNX Pruning{' '}
                  <span className="text-[9px] font-mono text-[#6E7681]">
                    (Est.)
                  </span>
                </span>
                <span className="font-mono text-[#E6EDF3] tabular-nums">
                  {config.channelPruning}%
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={40}
                step={1}
                value={config.channelPruning}
                onChange={(e) =>
                  onChangeConfig({ channelPruning: Number(e.target.value) })
                }
                className="w-full ide-slider"
              />
            </div>

            {/* Input Size */}
            <div>
              <label className="block text-[11px] text-[#8B949E] mb-1">
                Input Size
              </label>
              <select
                value={config.inputResolution}
                onChange={(e) =>
                  onChangeConfig({
                    inputResolution: e.target.value as InputResolution,
                  })
                }
                className="w-full bg-[#171B22] border border-[#262A34] rounded px-2.5 py-1.5 font-mono text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
              >
                <option value="320x320">320x320</option>
                <option value="416x416">416x416</option>
                <option value="640x640">640x640</option>
              </select>
            </div>

            {/* ION / SRAM Split */}
            <div>
              <div className="flex items-center justify-between text-[11px] mb-1">
                <span className="text-[#8B949E]">ION / SRAM Split</span>
                <span className="font-mono text-[#E6EDF3] tabular-nums">
                  {config.ionSramSplit}%
                </span>
              </div>
              <input
                type="range"
                min={5}
                max={45}
                step={1}
                value={config.ionSramSplit}
                onChange={(e) =>
                  onChangeConfig({ ionSramSplit: Number(e.target.value) })
                }
                className="w-full ide-slider"
              />
            </div>

            {/* Graph Op Fusion + FPS Cap */}
            <div className="grid grid-cols-2 gap-2 pt-0.5">
              <div>
                <label className="block text-[10px] text-[#8B949E] mb-1">
                  Op Fusion
                </label>
                <select
                  value={config.opFusion}
                  onChange={(e) =>
                    onChangeConfig({
                      opFusion: e.target.value as MlirConfig['opFusion'],
                    })
                  }
                  className="w-full bg-[#171B22] border border-[#262A34] rounded px-1.5 py-1 text-[11px] text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
                >
                  <option value="Conv_BN_ReLU">Conv+BN+ReLU</option>
                  <option value="Conv_BN_SiLU">Conv+BN+SiLU</option>
                  <option value="Disabled">Disabled</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] text-[#8B949E] mb-1">
                  FPS Limit
                </label>
                <select
                  value={config.fpsLimit}
                  onChange={(e) =>
                    onChangeConfig({ fpsLimit: Number(e.target.value) })
                  }
                  className="w-full bg-[#171B22] border border-[#262A34] rounded px-1.5 py-1 font-mono text-[11px] text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
                >
                  <option value={30}>30 FPS</option>
                  <option value={60}>60 FPS</option>
                  <option value={90}>90 FPS</option>
                </select>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Output & Communication */}
      <div>
        <button
          type="button"
          onClick={() => setCommOpen((v) => !v)}
          className="w-full px-3 py-2.5 flex items-center justify-between text-xs font-medium text-[#E6EDF3] hover:bg-[#161A22] cursor-pointer"
        >
          <span>Output & Communication</span>
          {commOpen ? (
            <ChevronDown className="w-3.5 h-3.5 text-[#8B949E]" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-[#8B949E]" />
          )}
        </button>

        {commOpen && (
          <div className="px-3 pb-4 space-y-3">
            {/* MQTT Toggle */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs text-[#E6EDF3]">
                  <Radio className="w-3.5 h-3.5 text-emerald-400" />
                  MQTT Client
                </span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={comm.mqttEnabled}
                  onClick={() =>
                    onChangeComm({ mqttEnabled: !comm.mqttEnabled })
                  }
                  className={`w-8 h-4.5 rounded-full p-0.5 transition-colors cursor-pointer ${
                    comm.mqttEnabled ? 'bg-emerald-500' : 'bg-[#262A34]'
                  }`}
                >
                  <div
                    className={`w-3.5 h-3.5 rounded-full bg-white transition-transform ${
                      comm.mqttEnabled ? 'translate-x-3.5' : 'translate-x-0'
                    }`}
                  />
                </button>
              </div>

              {comm.mqttEnabled && (
                <div className="space-y-1.5 pl-1">
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-[#8B949E] w-11 shrink-0">
                      Broker:
                    </span>
                    <input
                      type="text"
                      value={comm.mqttBroker}
                      onChange={(e) =>
                        onChangeComm({ mqttBroker: e.target.value })
                      }
                      className="flex-1 min-w-0 bg-[#171B22] border border-[#262A34] rounded px-2 py-1 font-mono text-[11px] text-[#E6EDF3] focus:outline-none focus:border-emerald-500"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-[#8B949E] w-11 shrink-0">
                      Topic:
                    </span>
                    <input
                      type="text"
                      value={comm.mqttTopic}
                      onChange={(e) =>
                        onChangeComm({ mqttTopic: e.target.value })
                      }
                      className="flex-1 min-w-0 bg-[#171B22] border border-[#262A34] rounded px-2 py-1 font-mono text-[11px] text-[#E6EDF3] focus:outline-none focus:border-emerald-500"
                    />
                  </div>
                </div>
              )}
            </div>

            {/* UART Toggle */}
            <div className="space-y-2 pt-2 border-t border-[#262A34]/70">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs text-[#E6EDF3]">
                  <Cable className="w-3.5 h-3.5 text-cyan-400" />
                  UART Serial
                </span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={comm.uartEnabled}
                  onClick={() =>
                    onChangeComm({ uartEnabled: !comm.uartEnabled })
                  }
                  className={`w-8 h-4.5 rounded-full p-0.5 transition-colors cursor-pointer ${
                    comm.uartEnabled ? 'bg-emerald-500' : 'bg-[#262A34]'
                  }`}
                >
                  <div
                    className={`w-3.5 h-3.5 rounded-full bg-white transition-transform ${
                      comm.uartEnabled ? 'translate-x-3.5' : 'translate-x-0'
                    }`}
                  />
                </button>
              </div>

              {comm.uartEnabled && (
                <div className="space-y-1.5 pl-1">
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-[#8B949E] w-14 shrink-0">
                      Baud Rate:
                    </span>
                    <select
                      value={comm.uartBaud}
                      onChange={(e) =>
                        onChangeComm({ uartBaud: Number(e.target.value) })
                      }
                      className="flex-1 bg-[#171B22] border border-[#262A34] rounded px-2 py-1 font-mono text-[11px] text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
                    >
                      <option value={9600}>9600</option>
                      <option value={115200}>115200</option>
                      <option value={921600}>921600</option>
                    </select>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-[#8B949E] w-14 shrink-0">
                      Tx/Rx:
                    </span>
                    <select
                      value={comm.uartPins}
                      onChange={(e) =>
                        onChangeComm({ uartPins: e.target.value })
                      }
                      className="flex-1 bg-[#171B22] border border-[#262A34] rounded px-2 py-1 font-mono text-[11px] text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
                    >
                      <option value="GPIO 14/15">GPIO 14/15</option>
                      <option value="GPIO 12/13">GPIO 12/13</option>
                      <option value="GPIO 4/5">GPIO 4/5</option>
                    </select>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
