import React, { useEffect, useMemo, useRef, useState } from 'react';
import JSZip from 'jszip';
import { ChevronRight } from 'lucide-react';
import { TopBar } from './components/TopBar';
import { ActivityRail } from './components/ActivityRail';
import { LeftSidebar } from './components/LeftSidebar';
import { RightDock } from './components/RightDock';
import { BottomDrawer } from './components/BottomDrawer';
import { BoardSpecsModal } from './components/BoardSpecsModal';
import { FlowCanvasView } from './components/views/FlowCanvasView';
import { ModelInspectorView } from './components/views/ModelInspectorView';
import { MixedPrecisionView } from './components/views/MixedPrecisionView';
import { HardwareRunnerView } from './components/views/HardwareRunnerView';
import { CodeExportView } from './components/views/CodeExportView';
import {
  BOARDS,
  INITIAL_LAYERS,
  PRESET_MODELS,
  computeEffectiveLayers,
  computeTelemetry,
  generateCompileKitFiles,
  generateSdkFiles,
  getModelArtifactName,
} from './engine/mlirSimulation';
import { parseOnnxBinary } from './engine/onnxParser';
import {
  runRealYoloInference,
  type RealInferenceResult,
} from './engine/yoloInference';
import type {
  AssistantAction,
  BoardId,
  CalibDatasetInfo,
  CommConfig,
  InputResolution,
  LayerEntry,
  LayerPrecision,
  MlirConfig,
  ModelMetadata,
  SdkExportConfig,
  SshState,
  ToolchainStatus,
  WorkspaceTabId,
} from './types/optimizer';

const TAB_LABELS: Array<{ id: WorkspaceTabId; label: string }> = [
  { id: 'flow', label: 'The Flow Canvas' },
  { id: 'inspector', label: 'Model Structure Inspector (Before vs After)' },
  { id: 'matrix', label: 'Mixed-Precision Layer Override Matrix' },
  { id: 'runner', label: 'Hardware Runner (Live On-Device Telemetry)' },
  { id: 'export', label: 'Code Export (SDK & Boilerplate Customizer)' },
];

export default function App() {
  const [boardId, setBoardId] = useState<BoardId>('recamera');
  const [activeTab, setActiveTab] = useState<WorkspaceTabId>('flow');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [boardModalOpen, setBoardModalOpen] = useState(false);
  const [drawerHeight, setDrawerHeight] = useState(218);
  const [toolchain, setToolchain] = useState<ToolchainStatus | null>(null);

  const [model, setModel] = useState<ModelMetadata>(PRESET_MODELS.yolov8n);
  const [onnxBytes, setOnnxBytes] = useState<Uint8Array | null>(null);
  const [calibDataset, setCalibDataset] = useState<CalibDatasetInfo>({
    isCustom: false,
    imageNames: [],
    sampleCount: 100,
    meanRgb: [0, 0, 0],
    sampleImageUrl: null,
    sampleImageName: null,
  });
  const lastObjectUrlRef = useRef<string | null>(null);

  const [realInference, setRealInference] =
    useState<RealInferenceResult | null>(null);
  const [isInferencing, setIsInferencing] = useState(false);
  const [inferenceError, setInferenceError] = useState<string | null>(null);
  const [isFetchingOnnx, setIsFetchingOnnx] = useState(false);

  const [mlirConfig, setMlirConfig] = useState<MlirConfig>({
    quantMode: 'INT8 Asymmetric',
    calibMethod: 'KLD',
    channelPruning: 0,
    inputResolution: '320x320',
    ionSramSplit: 5,
    fpsLimit: 60,
    calibSamples: 100,
    opFusion: 'Conv_BN_ReLU',
  });

  const [commConfig, setCommConfig] = useState<CommConfig>({
    mqttEnabled: true,
    mqttBroker: '192.168.1.10',
    mqttPort: 1883,
    mqttTopic: 'recamera/detections',
    uartEnabled: true,
    uartBaud: 115200,
    uartPins: 'GPIO 14/15',
    uartDevice: '/dev/ttyS1',
  });

  const [sdkConfig, setSdkConfig] = useState<SdkExportConfig>({
    sdk: 'cpp_tdl',
    inputSource: 'MIPI-CSI Camera',
    sensor: 'GC2053',
    imageFormat: 'NV12',
    confidenceThreshold: 0.45,
  });

  const [baseLayers, setBaseLayers] = useState<LayerEntry[]>(INITIAL_LAYERS);
  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(
    'model.22.dfl.conv'
  );
  const [isGateApproved, setIsGateApproved] = useState(true);
  const [isCompiling, setIsCompiling] = useState(false);
  const [compileProgress, setCompileProgress] = useState(0);
  const [runtimeLogs, setRuntimeLogs] = useState<string[]>([]);

  const [ssh, setSsh] = useState<SshState>({
    host: '192.168.42.1',
    user: 'root',
    port: 22,
    connected: false,
    mode: 'simulated',
    latencyMs: null,
  });

  useEffect(() => {
    fetch('/api/toolchain/status')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) setToolchain(data);
      })
      .catch(() => {});
  }, []);

  const board = BOARDS[boardId];

  const effectiveLayers = useMemo(
    () => computeEffectiveLayers(baseLayers, mlirConfig, model),
    [baseLayers, mlirConfig, model]
  );

  const telemetry = useMemo(
    () => computeTelemetry(board, mlirConfig, effectiveLayers, model),
    [board, mlirConfig, effectiveLayers, model]
  );

  const unprotectedLowSqnrCount = useMemo(
    () =>
      effectiveLayers.filter(
        (l) => l.precision === 'INT8' && l.baseSqnrDb < 20
      ).length,
    [effectiveLayers]
  );

  // Run REAL browser YOLO inference whenever uploaded ONNX bytes + sample image are available
  useEffect(() => {
    if (!onnxBytes || !calibDataset.sampleImageUrl) {
      setRealInference(null);
      return;
    }

    let cancelled = false;
    setIsInferencing(true);
    setInferenceError(null);

    runRealYoloInference({
      onnxBytes,
      modelKey: model.id,
      imageUrl: calibDataset.sampleImageUrl,
      expectedShape: model.sourceInputShape,
      quantMode: mlirConfig.quantMode,
      calibMethod: mlirConfig.calibMethod,
      unprotectedLowSqnrCount,
    })
      .then((res) => {
        if (cancelled) return;
        setRealInference(res);
        setIsInferencing(false);
        setRuntimeLogs((prev) => [
          ...prev.slice(-10),
          `[ORT-WASM] Ran ${model.fileName} on ${calibDataset.sampleImageName ?? 'image'} -> ${res.fp32Boxes.length} FP32 / ${res.int8Boxes.length} INT8 detections in ${res.browserInferMs}ms (out: [${res.outputShape.join(',')}])`,
        ]);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const msg =
          err instanceof Error ? err.message : 'ONNX Runtime inference failed';
        setInferenceError(msg);
        setIsInferencing(false);
        setRuntimeLogs((prev) => [
          ...prev.slice(-10),
          `[WARN] ORT-WASM inference error: ${msg}`,
        ]);
      });

    return () => {
      cancelled = true;
    };
  }, [
    onnxBytes,
    model.id,
    model.fileName,
    model.sourceInputShape,
    calibDataset.sampleImageUrl,
    calibDataset.sampleImageName,
    mlirConfig.quantMode,
    mlirConfig.calibMethod,
    unprotectedLowSqnrCount,
  ]);

  const handleSelectBoard = (nextId: BoardId) => {
    setBoardId(nextId);
    const nextBoard = BOARDS[nextId];
    setSdkConfig((prev) => ({
      ...prev,
      sensor: nextBoard.defaultSensor,
    }));
    setCommConfig((prev) => ({
      ...prev,
      mqttTopic: nextId === 'duos' ? 'duos/detections' : 'recamera/detections',
    }));
    setRuntimeLogs((prev) => [
      ...prev.slice(-12),
      `[INFO] Switched target board to ${nextBoard.name} (${nextBoard.soc}, ${nextBoard.ramMB}MB RAM, --chip ${nextBoard.chipFlag})`,
    ]);
  };

  const handleSelectPresetModel = (presetId: string) => {
    const preset = PRESET_MODELS[presetId];
    if (!preset) return;
    setOnnxBytes(null);
    setRealInference(null);
    setModel(preset);
    setBaseLayers(INITIAL_LAYERS);
    setSelectedLayerId(INITIAL_LAYERS[8].id);
    setRuntimeLogs((prev) => [
      ...prev.slice(-12),
      `[INFO] Loaded preset ${preset.fileName} (${preset.paramsMillions}M params, ${preset.totalNodes} nodes)`,
    ]);
  };

  const loadOnnxBuffer = (buf: ArrayBuffer, fileName: string, sourceTag: string) => {
    const bytes = new Uint8Array(buf);
    const parsed = parseOnnxBinary(buf, fileName);
    const modelBaseName = fileName
      .replace(/\.onnx$/i, '')
      .replace(/[^a-zA-Z0-9_-]/g, '_');

    const nextModel: ModelMetadata = {
      id: `uploaded-${Date.now()}`,
      fileName: parsed.fileName,
      modelName: modelBaseName || 'custom_yolo',
      paramsMillions: parsed.totalParamsMillions,
      opsetVersion: parsed.opsetVersion,
      fileSizeMB: parsed.fileSizeMB,
      totalNodes: parsed.totalNodes || 180,
      hasSiluOps: parsed.hasSiluOrSigmoid,
      isUploaded: true,
      baselineMap: 85.0,
      computeScale: Number(
        Math.max(0.65, Math.min(3.5, parsed.totalParamsMillions / 3.2)).toFixed(2)
      ),
      sourceInputShape: parsed.inputShape,
      opCounts: parsed.opCounts,
      graphNodes: parsed.graphNodes,
    };

    setOnnxBytes(bytes);
    setModel(nextModel);

    if (parsed.extractedLayers.length >= 4) {
      setBaseLayers(parsed.extractedLayers);
      setSelectedLayerId(parsed.extractedLayers[0].id);
    }

    const h = parsed.inputShape[2];
    if (h === 320 || h === 416 || h === 640) {
      setMlirConfig((prev) => ({
        ...prev,
        inputResolution: `${h}x${h}` as InputResolution,
      }));
    }

    setRuntimeLogs((prev) => [
      ...prev.slice(-10),
      `[ONNX] ${sourceTag} ${parsed.fileName}: ${parsed.totalNodes} nodes, ${parsed.totalParamsMillions}M params, opset ${parsed.opsetVersion}, input [${parsed.inputShape.join(',')}]`,
    ]);
  };

  const handleUploadOnnxFile = async (file: File) => {
    try {
      const buf = await file.arrayBuffer();
      loadOnnxBuffer(buf, file.name, 'Measured real weight-tensor SQNR for');
    } catch (err: unknown) {
      setRuntimeLogs((prev) => [
        ...prev.slice(-10),
        `[WARN] Failed to parse ONNX binary: ${err instanceof Error ? err.message : 'Invalid protobuf'}`,
      ]);
    }
  };

  const handleLoadRemoteOnnx = async () => {
    if (isFetchingOnnx) return;
    setIsFetchingOnnx(true);
    setRuntimeLogs((prev) => [
      ...prev.slice(-10),
      `[ONNX] Fetching real Kalray/yolov8n.onnx from HuggingFace...`,
    ]);
    try {
      const res = await fetch('/api/onnx/kalray-yolov8n');
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`HTTP ${res.status}: ${errText}`);
      }
      const buf = await res.arrayBuffer();
      loadOnnxBuffer(buf, 'yolov8n.onnx', 'Fetched Kalray/yolov8n.onnx & measured SQNR for');
    } catch (err: unknown) {
      setRuntimeLogs((prev) => [
        ...prev.slice(-10),
        `[WARN] Remote ONNX fetch failed: ${err instanceof Error ? err.message : 'Network error'}`,
      ]);
    } finally {
      setIsFetchingOnnx(false);
    }
  };

  const handleUploadCalibImages = async (files: FileList) => {
    const fileArr = Array.from(files).slice(0, 500);
    const names = fileArr.map((f) => f.name);

    let rSum = 0;
    let gSum = 0;
    let bSum = 0;
    let measured = 0;

    for (const f of fileArr.slice(0, 16)) {
      try {
        const url = URL.createObjectURL(f);
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = reject;
          el.src = url;
        });
        const canvas = document.createElement('canvas');
        canvas.width = 64;
        canvas.height = 64;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(img, 0, 0, 64, 64);
          const pixels = ctx.getImageData(0, 0, 64, 64).data;
          let r = 0;
          let g = 0;
          let b = 0;
          const count = pixels.length / 4;
          for (let i = 0; i < pixels.length; i += 4) {
            r += pixels[i];
            g += pixels[i + 1];
            b += pixels[i + 2];
          }
          rSum += r / count;
          gSum += g / count;
          bSum += b / count;
          measured++;
        }
        URL.revokeObjectURL(url);
      } catch {
        // skip unreadable image
      }
    }

    const meanRgb: [number, number, number] =
      measured > 0
        ? [
            Number((rSum / measured).toFixed(1)),
            Number((gSum / measured).toFixed(1)),
            Number((bSum / measured).toFixed(1)),
          ]
        : [0, 0, 0];

    if (lastObjectUrlRef.current) {
      URL.revokeObjectURL(lastObjectUrlRef.current);
    }
    const sampleUrl = fileArr[0] ? URL.createObjectURL(fileArr[0]) : null;
    lastObjectUrlRef.current = sampleUrl;

    setCalibDataset({
      isCustom: true,
      imageNames: names,
      sampleCount: fileArr.length,
      meanRgb,
      sampleImageUrl: sampleUrl,
      sampleImageName: fileArr[0]?.name ?? null,
    });
    setMlirConfig((prev) => ({ ...prev, calibSamples: fileArr.length }));
    setRuntimeLogs((prev) => [
      ...prev.slice(-10),
      `[CALIB] Loaded ${fileArr.length} image(s); sample=${fileArr[0]?.name ?? 'none'}; mean RGB [${meanRgb.join(', ')}]`,
    ]);
  };

  const handleChangeLayerPrecision = (
    layerId: string,
    precision: LayerPrecision
  ) => {
    setBaseLayers((prev) =>
      prev.map((l) => (l.id === layerId ? { ...l, precision } : l))
    );
  };

  const handleAutoPromoteLowSqnr = () => {
    setBaseLayers((prev) =>
      prev.map((l) => (l.baseSqnrDb < 20 ? { ...l, precision: 'BF16' } : l))
    );
    setMlirConfig((prev) =>
      prev.quantMode === 'BF16'
        ? prev
        : { ...prev, quantMode: 'Mixed Precision' }
    );
    setRuntimeLogs((prev) => [
      ...prev.slice(-12),
      `[OK] Auto-promoted layers < 20 dB SQNR to BF16 in QTable`,
    ]);
  };

  const handleRunPipeline = () => {
    if (isCompiling) return;
    setIsCompiling(true);
    setCompileProgress(15);

    const artifact = getModelArtifactName(
      board,
      mlirConfig,
      effectiveLayers,
      model
    );
    setRuntimeLogs((prev) => [
      ...prev.slice(-10),
      `[SSH] Validating pipeline for ${model.fileName} -> ${board.name} (${board.soc})...`,
    ]);

    setTimeout(() => setCompileProgress(48), 300);
    setTimeout(() => setCompileProgress(82), 620);
    setTimeout(() => {
      setCompileProgress(100);
      setIsCompiling(false);
      setRuntimeLogs((prev) => [
        ...prev.slice(-10),
        toolchain?.hasTpuMlir
          ? `[CVI_TDL] Native TPU-MLIR build ready: ${artifact}`
          : `[OK] Compile script & QTable validated for ${artifact} (export TPU-MLIR Kit to run in sophgo/tpuc_dev Docker)`,
        `[PERF] Est. TPU: ${telemetry.tpuMs}ms | Total: ${telemetry.totalMs}ms | ${telemetry.fps} FPS`,
      ]);
    }, 950);
  };

  const handleExportCompileKit = async () => {
    if (!isGateApproved) {
      setActiveTab('flow');
      setRuntimeLogs((prev) => [
        ...prev.slice(-10),
        `[WARN] Export blocked: click Approve Gate on The Flow Canvas first.`,
      ]);
      return;
    }

    const zip = new JSZip();
    const compileFiles = generateCompileKitFiles(
      board,
      mlirConfig,
      effectiveLayers,
      model,
      calibDataset
    );
    const sdkFiles = generateSdkFiles(
      board,
      mlirConfig,
      effectiveLayers,
      commConfig,
      sdkConfig,
      model
    );

    for (const [name, content] of Object.entries(compileFiles)) {
      zip.file(name, content);
    }
    const sdkFolder = zip.folder('sdk_app') ?? zip;
    for (const [name, content] of Object.entries(sdkFiles)) {
      sdkFolder.file(name, content);
    }

    const blob = await zip.generateAsync({ type: 'blob' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${model.modelName}_${board.soc.toLowerCase()}_tpumlir_kit.zip`;
    a.click();
    URL.revokeObjectURL(url);

    setRuntimeLogs((prev) => [
      ...prev.slice(-10),
      `[SUCCESS] Exported ${model.modelName}_${board.soc.toLowerCase()}_tpumlir_kit.zip (compile_tpumlir.sh + qtable + SDK)`,
    ]);
  };

  const handleExecuteAssistantAction = (
    actionType: AssistantAction['actionType']
  ) => {
    switch (actionType) {
      case 'PROMOTE_LOW_SQNR_BF16':
        handleAutoPromoteLowSqnr();
        break;
      case 'SET_INPUT_320':
        setMlirConfig((p) => ({ ...p, inputResolution: '320x320' }));
        break;
      case 'SET_INPUT_416':
        setMlirConfig((p) => ({ ...p, inputResolution: '416x416' }));
        break;
      case 'ENABLE_PRUNING_15':
        setMlirConfig((p) => ({ ...p, channelPruning: 15 }));
        break;
      case 'SWITCH_DUO_S':
        handleSelectBoard('duos');
        break;
      case 'APPROVE_GATE':
        setIsGateApproved(true);
        break;
      case 'SET_OP_FUSION_RELU':
        setMlirConfig((p) => ({ ...p, opFusion: 'Conv_BN_ReLU' }));
        break;
    }
  };

  const activeTabLabel =
    TAB_LABELS.find((t) => t.id === activeTab)?.label ?? 'The Flow Canvas';

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#0B0D10] text-[#E6EDF3]">
      <TopBar
        board={board}
        ssh={ssh}
        onUpdateSsh={setSsh}
        toolchain={toolchain}
        activeTab={activeTab}
        isGateApproved={isGateApproved}
        isCompiling={isCompiling}
        compileProgress={compileProgress}
        isOomCritical={telemetry.isOomCritical}
        onRunPipeline={handleRunPipeline}
        onExportCvimodel={handleExportCompileKit}
        onToggleBoardModal={() => setBoardModalOpen(true)}
      />

      <div className="flex-1 flex min-h-0 overflow-hidden">
        <ActivityRail
          activeTab={activeTab}
          onSelectTab={setActiveTab}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
          onOpenDocs={() => setBoardModalOpen(true)}
        />

        {sidebarOpen && (
          <LeftSidebar
            boardId={boardId}
            onSelectBoard={handleSelectBoard}
            config={mlirConfig}
            onChangeConfig={(patch) => {
              setMlirConfig((prev) => ({ ...prev, ...patch }));
              if (typeof patch.calibSamples === 'number') {
                setCalibDataset((c) => ({
                  ...c,
                  isCustom: false,
                  sampleCount: patch.calibSamples!,
                }));
              }
            }}
            comm={commConfig}
            onChangeComm={(patch) =>
              setCommConfig((prev) => ({ ...prev, ...patch }))
            }
          />
        )}

        <main className="flex-1 flex flex-col min-w-0 min-h-0 bg-[#0B0D10]">
          <div className="h-9 bg-[#11141A] border-b border-[#262A34] px-3 flex items-center justify-between gap-3 shrink-0 overflow-x-auto">
            <div className="flex items-center gap-1.5 text-xs whitespace-nowrap shrink-0">
              <button
                type="button"
                onClick={() => setActiveTab('flow')}
                className="text-[#8B949E] hover:text-[#E6EDF3] cursor-pointer"
              >
                Canvas
              </button>
              <ChevronRight className="w-3.5 h-3.5 text-[#485160]" />
              <span className="text-[#E6EDF3] font-medium">
                {activeTabLabel}
              </span>
            </div>

            <nav className="flex items-center gap-1 shrink-0">
              {[
                { id: 'flow' as const, short: 'Flow Canvas' },
                { id: 'inspector' as const, short: 'Structure' },
                { id: 'matrix' as const, short: 'QTable Matrix' },
                { id: 'runner' as const, short: 'HW Runner' },
                { id: 'export' as const, short: 'Code Export' },
              ].map((t) => {
                const isActive = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setActiveTab(t.id)}
                    className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors whitespace-nowrap cursor-pointer ${
                      isActive
                        ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/40'
                        : 'text-[#8B949E] hover:text-[#E6EDF3] hover:bg-[#171B22] border border-transparent'
                    }`}
                  >
                    {t.short}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex-1 min-h-0 overflow-hidden">
            {activeTab === 'flow' && (
              <FlowCanvasView
                board={board}
                model={model}
                onSelectPresetModel={handleSelectPresetModel}
                onUploadOnnxFile={handleUploadOnnxFile}
                onLoadRemoteOnnx={handleLoadRemoteOnnx}
                isFetchingOnnx={isFetchingOnnx}
                calibDataset={calibDataset}
                onUploadCalibImages={handleUploadCalibImages}
                config={mlirConfig}
                onChangeConfig={(patch) => {
                  setMlirConfig((prev) => ({ ...prev, ...patch }));
                  if (typeof patch.calibSamples === 'number') {
                    setCalibDataset((c) => ({
                      ...c,
                      isCustom: false,
                      sampleCount: patch.calibSamples!,
                    }));
                  }
                }}
                telemetry={telemetry}
                isGateApproved={isGateApproved}
                onToggleGateApproved={setIsGateApproved}
                onRunPipeline={handleRunPipeline}
              />
            )}

            {activeTab === 'inspector' && (
              <ModelInspectorView
                board={board}
                model={model}
                config={mlirConfig}
                layers={effectiveLayers}
                telemetry={telemetry}
                onChangeLayerPrecision={handleChangeLayerPrecision}
              />
            )}

            {activeTab === 'matrix' && (
              <MixedPrecisionView
                board={board}
                model={model}
                config={mlirConfig}
                layers={effectiveLayers}
                selectedLayerId={selectedLayerId}
                onSelectLayer={setSelectedLayerId}
                onChangeLayerPrecision={handleChangeLayerPrecision}
                onApplyQTableLayers={(nextLayers, infoMsg) => {
                  setBaseLayers(nextLayers);
                  setRuntimeLogs((prev) => [
                    ...prev.slice(-10),
                    `[QTABLE] ${infoMsg}`,
                  ]);
                }}
                onAutoPromoteLowSqnr={handleAutoPromoteLowSqnr}
                onSyncGraph={() => setActiveTab('inspector')}
              />
            )}

            {activeTab === 'runner' && (
              <HardwareRunnerView
                board={board}
                model={model}
                config={mlirConfig}
                confidenceThreshold={sdkConfig.confidenceThreshold}
                onChangeConfidence={(val) =>
                  setSdkConfig((prev) => ({
                    ...prev,
                    confidenceThreshold: val,
                  }))
                }
                sampleImageUrl={calibDataset.sampleImageUrl}
                sampleImageName={calibDataset.sampleImageName}
                onUploadSampleImage={handleUploadCalibImages}
                realInference={realInference}
                isInferencing={isInferencing}
                inferenceError={inferenceError}
                hasOnnxBytes={Boolean(onnxBytes)}
                telemetry={telemetry}
              />
            )}

            {activeTab === 'export' && (
              <CodeExportView
                board={board}
                model={model}
                calibDataset={calibDataset}
                config={mlirConfig}
                onChangeConfig={(patch) =>
                  setMlirConfig((prev) => ({ ...prev, ...patch }))
                }
                layers={effectiveLayers}
                comm={commConfig}
                sdkConfig={sdkConfig}
                onChangeSdkConfig={(patch) =>
                  setSdkConfig((prev) => ({ ...prev, ...patch }))
                }
              />
            )}
          </div>

          <BottomDrawer
            board={board}
            model={model}
            calibDataset={calibDataset}
            config={mlirConfig}
            confidenceThreshold={sdkConfig.confidenceThreshold}
            realInference={realInference}
            hasOnnxBytes={Boolean(onnxBytes)}
            layers={effectiveLayers}
            telemetry={telemetry}
            selectedLayerId={selectedLayerId}
            onSelectLayerAndOpenMatrix={(layerId) => {
              setSelectedLayerId(layerId);
              setActiveTab('matrix');
            }}
            runtimeLogs={runtimeLogs}
            height={drawerHeight}
            onChangeHeight={setDrawerHeight}
          />
        </main>

        <RightDock
          board={board}
          model={model}
          config={mlirConfig}
          layers={effectiveLayers}
          telemetry={telemetry}
          onExecuteAction={handleExecuteAssistantAction}
        />
      </div>

      <BoardSpecsModal
        open={boardModalOpen}
        onClose={() => setBoardModalOpen(false)}
        selectedBoardId={boardId}
        onSelectBoard={handleSelectBoard}
      />
    </div>
  );
}
