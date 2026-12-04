import React, { useState } from 'react';
import {
  Cpu,
  Download,
  Play,
  Terminal,
  CheckCircle2,
  AlertTriangle,
  Wifi,
  RefreshCw,
  Copy,
  Check,
  X,
} from 'lucide-react';
import type {
  BoardSpec,
  SshState,
  ToolchainStatus,
  WorkspaceTabId,
} from '../types/optimizer';

interface TopBarProps {
  board: BoardSpec;
  ssh: SshState;
  onUpdateSsh: (next: SshState) => void;
  toolchain: ToolchainStatus | null;
  activeTab: WorkspaceTabId;
  isGateApproved: boolean;
  isCompiling: boolean;
  compileProgress: number;
  isOomCritical: boolean;
  onRunPipeline: () => void;
  onExportCvimodel: () => void;
  onToggleBoardModal: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  board,
  ssh,
  onUpdateSsh,
  toolchain,
  activeTab,
  isGateApproved,
  isCompiling,
  compileProgress,
  isOomCritical,
  onRunPipeline,
  onExportCvimodel,
  onToggleBoardModal,
}) => {
  const [sshPopoverOpen, setSshPopoverOpen] = useState(false);
  const [hostDraft, setHostDraft] = useState(ssh.host);
  const [pinging, setPinging] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const handleTestSsh = async () => {
    const targetHost = hostDraft.trim() || '192.168.42.1';
    setPinging(true);
    try {
      const res = await fetch('/api/ssh/probe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ host: targetHost, port: ssh.port }),
      });
      const data = await res.json();
      onUpdateSsh({
        ...ssh,
        host: targetHost,
        connected: Boolean(data.reachable),
        mode: 'live_tcp',
        latencyMs: data.reachable ? Number(data.latencyMs) : null,
        lastError: data.reachable
          ? undefined
          : data.error || 'Target unreachable from host',
      });
    } catch (err: unknown) {
      onUpdateSsh({
        ...ssh,
        host: targetHost,
        connected: false,
        mode: 'live_tcp',
        latencyMs: null,
        lastError: err instanceof Error ? err.message : 'Probe failed',
      });
    } finally {
      setPinging(false);
    }
  };

  const handleCopySsh = () => {
    navigator.clipboard?.writeText(`ssh ${ssh.user}@${ssh.host}`);
    setCopiedCmd(true);
    setTimeout(() => setCopiedCmd(false), 1500);
  };

  const sshLabel =
    ssh.mode === 'simulated'
      ? `SSH: ${ssh.host} (Sim)`
      : ssh.connected
      ? `SSH: ${ssh.host} (${ssh.latencyMs ?? 1}ms)`
      : `SSH: ${ssh.host} (Offline)`;

  return (
    <header className="h-12 bg-[#11141A] border-b border-[#262A34] px-3 flex items-center justify-between gap-4 shrink-0 select-none z-30 relative">
      {/* Left: Brand + Hardware Spec Badge */}
      <div className="flex items-center gap-3 min-w-0">
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="w-7 h-7 rounded-md bg-emerald-500/15 border border-emerald-500/40 flex items-center justify-center text-emerald-400">
            <Cpu className="w-4 h-4" />
          </div>
          <span className="text-[15px] font-semibold tracking-tight text-[#E6EDF3] whitespace-nowrap">
            TPU Model Optimizer
          </span>
        </div>

        <button
          type="button"
          onClick={onToggleBoardModal}
          title="Inspect or switch Sophon SG200X target hardware"
          className={`hidden sm:flex items-center gap-2 px-2.5 py-1 rounded text-xs font-mono border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
            isOomCritical
              ? 'bg-amber-500/10 border-amber-500/40 text-amber-300 hover:bg-amber-500/20'
              : 'bg-[#171B22] border-[#262A34] text-emerald-400 hover:border-[#384050]'
          }`}
        >
          <span>{board.soc}</span>
          <span className="text-[#566070]">•</span>
          <span className="text-[#C9D1D9]">{board.npuTops}</span>
          <span className="text-[#566070]">•</span>
          <span className={isOomCritical ? 'text-amber-300' : 'text-[#C9D1D9]'}>
            {board.ramMB}MB RAM
          </span>
        </button>

        {toolchain && (
          <span
            title={
              toolchain.hasTpuMlir
                ? 'Native TPU-MLIR compiler detected on host'
                : 'Running in browser/cloud mode: generates executable TPU-MLIR Docker & shell compile scripts'
            }
            className="hidden xl:inline-flex items-center px-2 py-0.5 rounded bg-[#14171D] border border-[#262A34] text-[10px] font-mono text-[#8B949E]"
          >
            {toolchain.hasTpuMlir ? 'TPU-MLIR: Native' : 'Toolchain: Script Export'}
          </span>
        )}
      </div>

      {/* Right: SSH Pill + Run Pipeline / Push & Run + Export */}
      <div className="flex items-center gap-2 shrink-0">
        {/* SSH Status Button & Popover */}
        <div className="relative">
          <button
            type="button"
            onClick={() => setSshPopoverOpen((v) => !v)}
            className={`h-8 px-2.5 rounded-md border text-xs font-mono flex items-center gap-2 transition-colors whitespace-nowrap cursor-pointer ${
              ssh.connected && ssh.mode === 'live_tcp'
                ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-300 hover:bg-emerald-500/15'
                : ssh.mode === 'simulated'
                ? 'bg-cyan-500/10 border-cyan-500/35 text-cyan-300 hover:bg-cyan-500/15'
                : 'bg-[#171B22] border-amber-500/40 text-amber-300 hover:text-amber-200'
            }`}
          >
            <Terminal className="w-3.5 h-3.5 shrink-0" />
            <span>{sshLabel}</span>
          </button>

          {sshPopoverOpen && (
            <div className="absolute right-0 mt-2 w-80 bg-[#14171D] border border-[#262A34] rounded-lg shadow-2xl p-3.5 z-50">
              <div className="flex items-center justify-between mb-2.5">
                <div className="flex items-center gap-2">
                  <Wifi className="w-3.5 h-3.5 text-emerald-400" />
                  <span className="text-xs font-semibold text-[#E6EDF3]">
                    USB-NCM / SSH Probe ({board.name})
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setSshPopoverOpen(false)}
                  className="text-[#8B949E] hover:text-[#E6EDF3] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="space-y-2.5 text-xs">
                <div>
                  <label className="block text-[11px] text-[#8B949E] mb-1">
                    Device IP (Real TCP Port 22 Probe)
                  </label>
                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      value={hostDraft}
                      onChange={(e) => setHostDraft(e.target.value)}
                      className="flex-1 bg-[#0B0D10] border border-[#262A34] rounded px-2 py-1.5 font-mono text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500"
                    />
                    <button
                      type="button"
                      onClick={handleTestSsh}
                      disabled={pinging}
                      className="px-2.5 py-1.5 bg-emerald-600 hover:bg-emerald-500 text-white rounded text-xs font-medium flex items-center gap-1 cursor-pointer disabled:opacity-60"
                    >
                      <RefreshCw
                        className={`w-3 h-3 ${pinging ? 'animate-spin' : ''}`}
                      />
                      Probe
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between bg-[#0B0D10] border border-[#262A34] rounded px-2.5 py-1.5 font-mono text-[11px]">
                  <span className="text-[#8B949E]">
                    ssh {ssh.user}@{ssh.host}
                  </span>
                  <button
                    type="button"
                    onClick={handleCopySsh}
                    className="text-cyan-400 hover:text-cyan-300 flex items-center gap-1 cursor-pointer"
                  >
                    {copiedCmd ? (
                      <>
                        <Check className="w-3 h-3" /> Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" /> Copy
                      </>
                    )}
                  </button>
                </div>

                {ssh.lastError && !ssh.connected && (
                  <div className="p-2 rounded bg-amber-500/10 border border-amber-500/35 text-[11px] font-mono text-amber-200 break-words">
                    {ssh.lastError}
                  </div>
                )}

                <div className="flex items-center justify-between pt-1 text-[11px] text-[#8B949E]">
                  <span>
                    Mode:{' '}
                    <span className="text-[#E6EDF3] font-mono">
                      {ssh.mode === 'simulated' ? 'Simulation' : 'Live TCP'}
                    </span>
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateSsh({
                        ...ssh,
                        mode: ssh.mode === 'simulated' ? 'live_tcp' : 'simulated',
                        connected: ssh.mode !== 'simulated',
                        lastError: undefined,
                      })
                    }
                    className="text-cyan-400 hover:text-cyan-300 underline cursor-pointer"
                  >
                    {ssh.mode === 'simulated'
                      ? 'Switch to Live Probe'
                      : 'Use Sim Preview'}
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Run Pipeline / Push & Run CTA */}
        <button
          type="button"
          onClick={onRunPipeline}
          disabled={isCompiling}
          className="h-8 px-3 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:bg-emerald-700/60 text-white text-xs font-medium flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          {isCompiling ? (
            <>
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
              <span className="tabular-nums">Compiling {compileProgress}%</span>
            </>
          ) : (
            <>
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>
                {activeTab === 'runner' || activeTab === 'export'
                  ? 'Push & Run'
                  : 'Run Pipeline'}
              </span>
            </>
          )}
        </button>

        {/* Export TPU-MLIR Build Kit / .cvimodel */}
        <button
          type="button"
          onClick={onExportCvimodel}
          title={
            isGateApproved
              ? toolchain?.hasTpuMlir
                ? 'Export compiled .cvimodel'
                : 'Download executable TPU-MLIR compile kit (.zip) with compile_tpumlir.sh & qtable'
              : 'Requires Approval Gate sign-off in Flow Canvas'
          }
          className={`h-8 px-3 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
            isGateApproved
              ? 'bg-[#171B22] border-[#303642] text-[#E6EDF3] hover:bg-[#1E232D] hover:border-emerald-500/50'
              : 'bg-[#14171D] border-[#262A34] text-[#8B949E] hover:text-[#E6EDF3]'
          }`}
        >
          {isGateApproved ? (
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
          ) : (
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
          )}
          <Download className="w-3.5 h-3.5" />
          <span>
            {toolchain?.hasTpuMlir ? 'Export .cvimodel' : 'Export TPU-MLIR Kit'}
          </span>
        </button>
      </div>
    </header>
  );
};
