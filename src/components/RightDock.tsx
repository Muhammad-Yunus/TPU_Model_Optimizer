import React, { useEffect, useRef, useState } from 'react';
import {
  Send,
  RotateCcw,
  Sparkles,
  Bot,
  User,
  AlertCircle,
} from 'lucide-react';
import type {
  AssistantAction,
  BoardSpec,
  ChatMessage,
  LayerEntry,
  MlirConfig,
  ModelMetadata,
  TelemetrySnapshot,
} from '../types/optimizer';

interface RightDockProps {
  board: BoardSpec;
  model: ModelMetadata;
  config: MlirConfig;
  layers: LayerEntry[];
  telemetry: TelemetrySnapshot;
  onExecuteAction: (action: AssistantAction['actionType']) => void;
}

export const RightDock: React.FC<RightDockProps> = ({
  board,
  model,
  config,
  layers,
  telemetry,
  onExecuteAction,
}) => {
  const [sparklinePoints, setSparklinePoints] = useState<number[]>([
    41.2, 42.1, 41.8, 42.6, 42.4, 43.0, 42.7, 42.9,
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const lowestLayer = [...layers].sort((a, b) => a.sqnrDb - b.sqnrDb)[0];

  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'init-1',
      role: 'user',
      text: `Analyze ${model.fileName} INT8 sensitivity for ${board.name}.`,
      timestamp: 'Just now',
    },
    {
      id: 'init-2',
      role: 'assistant',
      text: lowestLayer
        ? `${lowestLayer.id} has the lowest INT8 SQNR (${lowestLayer.sqnrDb} dB). Promoting layers < 20 dB to BF16 recovers mAP within ${board.name}'s ${board.ramMB}MB RAM budget.`
        : `Ready to analyze ${model.fileName} on ${board.soc}.`,
      actions: [
        {
          label: 'Promote < 20 dB to BF16',
          actionType: 'PROMOTE_LOW_SQNR_BF16',
        },
      ],
      timestamp: 'Just now',
    },
  ]);

  useEffect(() => {
    setMessages((prev) => {
      if (prev.length !== 2 || prev[0]?.id !== 'init-1') return prev;
      return [
        {
          id: 'init-1',
          role: 'user',
          text: `Analyze ${model.fileName} INT8 sensitivity for ${board.name}.`,
          timestamp: 'Just now',
        },
        {
          id: 'init-2',
          role: 'assistant',
          text: lowestLayer
            ? `${lowestLayer.id} has the lowest INT8 SQNR (${lowestLayer.sqnrDb} dB). Promoting layers < 20 dB to BF16 recovers mAP within ${board.name}'s ${board.ramMB}MB RAM budget.`
            : `Ready to analyze ${model.fileName} on ${board.soc}.`,
          actions: [
            {
              label: 'Promote < 20 dB to BF16',
              actionType: 'PROMOTE_LOW_SQNR_BF16',
            },
          ],
          timestamp: 'Just now',
        },
      ];
    });
  }, [model.fileName, board.name, board.ramMB, board.soc, lowestLayer?.id, lowestLayer?.sqnrDb]);

  const chatEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setSparklinePoints((prev) => {
      const jittered = Number(
        Math.max(5, telemetry.fps + (Math.random() - 0.5) * 0.8).toFixed(1)
      );
      return [...prev.slice(-15), jittered];
    });
  }, [telemetry.fps]);

  useEffect(() => {
    const id = setInterval(() => {
      setSparklinePoints((prev) => {
        const nextVal = Number(
          Math.max(5, telemetry.fps + (Math.random() - 0.5) * 0.6).toFixed(1)
        );
        return [...prev.slice(-15), nextVal];
      });
    }, 2200);
    return () => clearInterval(id);
  }, [telemetry.fps]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const minVal = Math.min(...sparklinePoints) - 2;
  const maxVal = Math.max(...sparklinePoints) + 2;
  const sparkPath = sparklinePoints
    .map((val, idx) => {
      const x = (idx / Math.max(1, sparklinePoints.length - 1)) * 100;
      const y = 24 - ((val - minVal) / Math.max(1, maxVal - minVal)) * 20;
      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const sramPct = Math.min(
    100,
    Math.round((telemetry.totalUsedMB / telemetry.ramLimitMB) * 100)
  );
  const weightsPct = Math.min(
    100,
    (telemetry.weightsMB / telemetry.ramLimitMB) * 100
  );
  const actPct = Math.min(
    100 - weightsPct,
    (telemetry.activationsMB / telemetry.ramLimitMB) * 100
  );
  const ionPct = Math.min(
    100 - weightsPct - actPct,
    (telemetry.ionBufferMB / telemetry.ramLimitMB) * 100
  );

  const sendPrompt = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || loading) return;

    setErrorMsg(null);
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: trimmed,
      timestamp: new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
      }),
    };
    const nextMessages = [...messages, userMsg];
    setMessages(nextMessages);
    setInput('');
    setLoading(true);

    try {
      const res = await fetch('/api/assistant', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: trimmed,
          history: nextMessages.slice(-6).map((m) => ({
            role: m.role,
            text: m.text,
          })),
          context: {
            board: {
              name: board.name,
              soc: board.soc,
              ramMB: board.ramMB,
              chipFlag: board.chipFlag,
            },
            model: {
              fileName: model.fileName,
              paramsMillions: model.paramsMillions,
              totalNodes: model.totalNodes,
              opsetVersion: model.opsetVersion,
            },
            mlirConfig: config,
            telemetry: {
              fps: telemetry.fps,
              baselineMap: telemetry.baselineMap,
              quantizedMap: telemetry.quantizedMap,
              totalUsedMB: telemetry.totalUsedMB,
              ionBudgetMB: telemetry.ionBudgetMB,
              isOomCritical: telemetry.isOomCritical,
            },
            sensitiveLayers: layers
              .filter((l) => l.sqnrDb < 23 || l.precision !== 'INT8')
              .map((l) => ({
                id: l.id,
                sqnrDb: l.sqnrDb,
                precision: l.precision,
                sramKB: l.sramKB,
              })),
          },
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Server error (${res.status})`);
      }

      const aiMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: 'assistant',
        text: data.reply || 'No recommendation generated.',
        actions: Array.isArray(data.actions) ? data.actions : [],
        timestamp: new Date().toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
        }),
      };
      setMessages((prev) => [...prev, aiMsg]);
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Unable to reach AI Assistant.';
      setErrorMsg(msg);
    } finally {
      setLoading(false);
    }
  };

  const resetChat = () => {
    setErrorMsg(null);
    setMessages([
      {
        id: `init-reset-${Date.now()}`,
        role: 'assistant',
        text: `Context synced to ${model.fileName} on ${board.name} (${board.soc}, ${board.ramMB}MB RAM). Currently ${telemetry.fps} FPS and ${telemetry.quantizedMap}% mAP.`,
        actions: [
          {
            label: 'Promote < 20 dB to BF16',
            actionType: 'PROMOTE_LOW_SQNR_BF16',
          },
        ],
        timestamp: 'Now',
      },
    ]);
  };

  return (
    <aside className="w-[292px] bg-[#11141A] border-l border-[#262A34] flex flex-col shrink-0 overflow-hidden">
      {/* Live Telemetry Card */}
      <div className="p-3 border-b border-[#262A34] space-y-2.5 shrink-0">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-[#E6EDF3]">
            Telemetry{' '}
            <span className="text-[10px] font-normal font-mono text-[#6E7681]">
              (Est.)
            </span>
          </span>
          <span className="text-[10px] font-mono text-[#8B949E]">
            {board.soc} · {config.inputResolution}
          </span>
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="text-xl font-semibold font-mono tabular-nums text-[#E6EDF3]">
            {telemetry.fps}{' '}
            <span className="text-sm font-normal text-[#8B949E]">FPS</span>
          </div>
          <svg viewBox="0 0 100 26" className="w-24 h-6 overflow-visible">
            <path
              d={sparkPath}
              fill="none"
              stroke="#10B981"
              strokeWidth={1.6}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>

        <div className="flex items-center justify-between text-xs">
          <span className="text-[#8B949E]">mAP</span>
          <span className="font-mono tabular-nums text-[#E6EDF3]">
            {telemetry.baselineMap}%{' '}
            <span className="text-[#6E7681]">→</span>{' '}
            <span
              className={
                telemetry.mapDelta >= -1.5
                  ? 'text-emerald-400 font-semibold'
                  : 'text-amber-300 font-semibold'
              }
            >
              {telemetry.quantizedMap}%
            </span>
          </span>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#8B949E]">SRAM</span>
            <span
              className={`font-mono tabular-nums ${
                telemetry.isOomCritical
                  ? 'text-amber-300 font-semibold'
                  : 'text-[#C9D1D9]'
              }`}
            >
              {telemetry.totalUsedMB} / {telemetry.ramLimitMB} MB
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-[#1C212B] overflow-hidden">
            <div
              style={{ width: `${sramPct}%` }}
              className={`h-full rounded-full transition-all duration-300 ${
                telemetry.isOomCritical ? 'bg-amber-500' : 'bg-emerald-500'
              }`}
            />
          </div>
        </div>

        <div className="pt-1 space-y-1.5">
          <div className="text-[11px] font-medium text-[#C9D1D9]">
            2D SRAM Memory Arena Allocation
          </div>

          <div className="h-7 w-full rounded border border-[#262A34] bg-[#0B0D10] overflow-hidden flex">
            <div
              style={{ width: `${weightsPct}%` }}
              title={`Weights: ${telemetry.weightsMB} MB`}
              className="h-full bg-emerald-500/85 border-r border-[#0B0D10]"
            />
            <div
              style={{ width: `${actPct}%` }}
              title={`Activations: ${telemetry.activationsMB} MB`}
              className="h-full bg-cyan-500/80 border-r border-[#0B0D10]"
            />
            <div
              style={{ width: `${ionPct}%` }}
              title={`ION Buffer: ${telemetry.ionBufferMB} MB`}
              className="h-full bg-amber-500/75 border-r border-[#0B0D10]"
            />
            <div className="flex-1 h-full bg-[#161B23]" />
          </div>

          <div className="flex items-center justify-between text-[10px] font-mono text-[#8B949E] tabular-nums">
            <span>0</span>
            <span>W:{telemetry.weightsMB}M</span>
            <span>A:{telemetry.activationsMB}M</span>
            <span>ION:{telemetry.ionBufferMB}M</span>
            <span>{telemetry.ramLimitMB}M</span>
          </div>
        </div>
      </div>

      {/* AI Design Assistant */}
      <div className="flex-1 flex flex-col min-h-0">
        <div className="px-3 py-2 border-b border-[#262A34] flex items-center justify-between shrink-0">
          <div className="flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
            <span className="text-xs font-semibold text-[#E6EDF3]">
              AI Design Assistant
            </span>
          </div>
          <button
            type="button"
            onClick={resetChat}
            title="Reset assistant context"
            className="text-[#8B949E] hover:text-[#E6EDF3] cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-3 space-y-2.5 text-xs">
          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`rounded-md p-2.5 border ${
                msg.role === 'user'
                  ? 'bg-[#171B22] border-[#262A34]'
                  : 'bg-[#14171D] border-[#2A303C]'
              }`}
            >
              <div className="flex items-center gap-1.5 mb-1 text-[10px] font-medium text-[#8B949E]">
                {msg.role === 'user' ? (
                  <>
                    <User className="w-3 h-3 text-cyan-400" />
                    <span>User</span>
                  </>
                ) : (
                  <>
                    <Bot className="w-3 h-3 text-emerald-400" />
                    <span>Assistant</span>
                  </>
                )}
              </div>
              <p className="text-[#D0D7DE] leading-relaxed">{msg.text}</p>

              {msg.actions && msg.actions.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {msg.actions.map((act, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => onExecuteAction(act.actionType)}
                      className="px-2 py-1 rounded bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-[11px] font-medium text-emerald-300 transition-colors cursor-pointer"
                    >
                      {act.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}

          {loading && (
            <div className="rounded-md p-2.5 border border-[#262A34] bg-[#14171D] text-[11px] font-mono text-[#8B949E]">
              Analyzing {model.modelName} SQNR &amp; {board.soc} SRAM...
            </div>
          )}

          {errorMsg && (
            <div className="rounded-md p-2 border border-amber-500/40 bg-amber-500/10 text-[11px] text-amber-200 flex items-start gap-1.5">
              <AlertCircle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
              <span>{errorMsg}</span>
            </div>
          )}

          <div ref={chatEndRef} />
        </div>

        <div className="p-2.5 border-t border-[#262A34] space-y-2 shrink-0 bg-[#0E1116]">
          <div className="flex flex-wrap gap-1">
            {[
              'Recover mAP on INT8',
              'Optimize for 128MB RAM',
              'Max FPS settings',
            ].map((q) => (
              <button
                key={q}
                type="button"
                disabled={loading}
                onClick={() => sendPrompt(q)}
                className="px-2 py-0.5 rounded bg-[#171B22] hover:bg-[#1E242E] border border-[#262A34] text-[10px] text-[#8B949E] hover:text-[#E6EDF3] transition-colors cursor-pointer disabled:opacity-50"
              >
                {q}
              </button>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendPrompt(input);
            }}
            className="flex items-center gap-1.5"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask Assistant..."
              className="flex-1 min-w-0 bg-[#14171D] border border-[#262A34] rounded px-2.5 py-1.5 text-xs text-[#E6EDF3] placeholder:text-[#6E7681] focus:outline-none focus:border-emerald-500"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              aria-label="Send message"
              className="p-1.5 rounded bg-emerald-600 hover:bg-emerald-500 disabled:bg-[#1D222B] disabled:text-[#6E7681] text-white transition-colors cursor-pointer"
            >
              <Send className="w-3.5 h-3.5" />
            </button>
          </form>
        </div>
      </div>
    </aside>
  );
};
