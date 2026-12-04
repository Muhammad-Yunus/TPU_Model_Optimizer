import React, { useMemo, useState } from 'react';
import JSZip from 'jszip';
import {
  FolderOpen,
  FileCode,
  Download,
  Copy,
  Check,
  Terminal,
} from 'lucide-react';
import {
  generateCompileKitFiles,
  generateSdkFiles,
  getModelArtifactName,
} from '../../engine/mlirSimulation';
import type {
  BoardSpec,
  CalibDatasetInfo,
  CameraSensor,
  CommConfig,
  ImageFormat,
  IntegrationSdk,
  LayerEntry,
  MlirConfig,
  ModelMetadata,
  SdkExportConfig,
} from '../../types/optimizer';

interface CodeExportViewProps {
  board: BoardSpec;
  model: ModelMetadata;
  calibDataset: CalibDatasetInfo;
  config: MlirConfig;
  onChangeConfig: (patch: Partial<MlirConfig>) => void;
  layers: LayerEntry[];
  comm: CommConfig;
  sdkConfig: SdkExportConfig;
  onChangeSdkConfig: (patch: Partial<SdkExportConfig>) => void;
}

export const CodeExportView: React.FC<CodeExportViewProps> = ({
  board,
  model,
  calibDataset,
  config,
  onChangeConfig,
  layers,
  comm,
  sdkConfig,
  onChangeSdkConfig,
}) => {
  const files = useMemo<Record<string, string>>(() => {
    const sdkFiles = generateSdkFiles(
      board,
      config,
      layers,
      comm,
      sdkConfig,
      model
    );
    const mlirFiles = generateCompileKitFiles(
      board,
      config,
      layers,
      model,
      calibDataset
    );
    return {
      ...sdkFiles,
      'compile_tpumlir.sh': mlirFiles['compile_tpumlir.sh'],
    };
  }, [board, config, layers, comm, sdkConfig, model, calibDataset]);

  const fileNames = Object.keys(files);
  const [activeFile, setActiveFile] = useState<string>(fileNames[0]);
  const [copied, setCopied] = useState(false);
  const [zipping, setZipping] = useState(false);

  const currentFile = files[activeFile] ? activeFile : fileNames[0];
  const codeText = files[currentFile] ?? '';
  const workspaceDir =
    board.id === 'recamera' ? 'workspace_recamera/' : 'workspace_duos/';
  const modelName = getModelArtifactName(board, config, layers, model);

  const handleCopy = () => {
    navigator.clipboard?.writeText(codeText);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const handleDownloadZip = async () => {
    setZipping(true);
    try {
      const zip = new JSZip();
      const folder = zip.folder(workspaceDir.replace('/', '')) ?? zip;
      const sdkFiles = generateSdkFiles(
        board,
        config,
        layers,
        comm,
        sdkConfig,
        model
      );
      const compileFiles = generateCompileKitFiles(
        board,
        config,
        layers,
        model,
        calibDataset
      );

      for (const [name, content] of Object.entries({
        ...sdkFiles,
        ...compileFiles,
      })) {
        folder.file(name, content);
      }

      folder.file(
        'README.md',
        `# ${board.name} (${board.soc}) Edge YOLO Bundle\n\nModel: ${modelName}\nSource ONNX: ${model.fileName}\nSDK: ${sdkConfig.sdk}\nInput Source: ${sdkConfig.inputSource}\nSensor: ${sdkConfig.sensor} (${sdkConfig.imageFormat})\nResolution: ${config.inputResolution}\n`
      );
      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${board.id}_${model.modelName}_sdk_bundle.zip`;
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setZipping(false);
    }
  };

  return (
    <div className="p-3 h-full flex flex-col gap-3 overflow-hidden bg-[#0B0D10]">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 flex-1 min-h-0">
        {/* Left Column: Project Settings + Workspace File Tree */}
        <div className="lg:col-span-4 flex flex-col gap-3 min-h-0">
          <div className="rounded-lg bg-[#14171D] border border-[#262A34] p-3 space-y-2.5 overflow-y-auto">
            <div className="text-xs font-semibold text-[#E6EDF3]">
              Project Settings
            </div>

            <div>
              <label className="block text-[11px] text-[#8B949E] mb-1">
                Integration SDK
              </label>
              <select
                value={sdkConfig.sdk}
                onChange={(e) => {
                  const nextSdk = e.target.value as IntegrationSdk;
                  onChangeSdkConfig({ sdk: nextSdk });
                  setActiveFile(
                    nextSdk === 'python_pymlir' ? 'main.py' : 'main.cpp'
                  );
                }}
                className="w-full bg-[#171B22] border border-[#262A34] rounded px-2.5 py-1.5 text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
              >
                <option value="cpp_tdl">C++ TDL-SDK (Recommended)</option>
                <option value="python_pymlir">Python pymlir</option>
              </select>
            </div>

            <div>
              <label className="block text-[11px] text-[#8B949E] mb-1">
                Input Source
              </label>
              <select
                value={sdkConfig.inputSource}
                onChange={(e) =>
                  onChangeSdkConfig({
                    inputSource: e.target
                      .value as SdkExportConfig['inputSource'],
                  })
                }
                className="w-full bg-[#171B22] border border-[#262A34] rounded px-2.5 py-1.5 text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
              >
                <option value="MIPI-CSI Camera">MIPI-CSI Camera</option>
                <option value="RTSP Stream">RTSP Stream</option>
                <option value="Video File (/mnt/data)">
                  Video File (/mnt/data)
                </option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-[#8B949E] mb-1">
                  Camera Sensor
                </label>
                <select
                  value={sdkConfig.sensor}
                  onChange={(e) =>
                    onChangeSdkConfig({
                      sensor: e.target.value as CameraSensor,
                    })
                  }
                  className="w-full bg-[#171B22] border border-[#262A34] rounded px-2 py-1.5 font-mono text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
                >
                  <option value="GC2053">GC2053</option>
                  <option value="OV5647">OV5647</option>
                  <option value="GC2083">GC2083</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-[#8B949E] mb-1">
                  Image Format
                </label>
                <select
                  value={sdkConfig.imageFormat}
                  onChange={(e) =>
                    onChangeSdkConfig({
                      imageFormat: e.target.value as ImageFormat,
                    })
                  }
                  className="w-full bg-[#171B22] border border-[#262A34] rounded px-2 py-1.5 font-mono text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
                >
                  <option value="NV12">NV12</option>
                  <option value="RGB_PLANAR">RGB_PLANAR</option>
                  <option value="BGR_PACKED">BGR_PACKED</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-[#8B949E] mb-1">
                  FPS Limit
                </label>
                <select
                  value={config.fpsLimit}
                  onChange={(e) =>
                    onChangeConfig({ fpsLimit: Number(e.target.value) })
                  }
                  className="w-full bg-[#171B22] border border-[#262A34] rounded px-2 py-1.5 font-mono text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500 cursor-pointer"
                >
                  <option value={30}>30 FPS</option>
                  <option value={60}>60 FPS</option>
                  <option value={90}>90 FPS</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-[#8B949E] mb-1">
                  Conf. Thres
                </label>
                <input
                  type="number"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  value={sdkConfig.confidenceThreshold}
                  onChange={(e) =>
                    onChangeSdkConfig({
                      confidenceThreshold: Math.min(
                        0.95,
                        Math.max(0.1, Number(e.target.value) || 0.45)
                      ),
                    })
                  }
                  className="w-full bg-[#171B22] border border-[#262A34] rounded px-2 py-1.5 font-mono text-xs text-[#E6EDF3] focus:outline-none focus:border-emerald-500"
                />
              </div>
            </div>
          </div>

          <div className="rounded-lg bg-[#14171D] border border-[#262A34] p-3 flex-1 min-h-0 overflow-y-auto">
            <div className="text-xs font-semibold text-[#E6EDF3] mb-2">
              Workspace Files
            </div>
            <div className="space-y-1 font-mono text-xs">
              <div className="flex items-center gap-1.5 text-[#C9D1D9] py-1">
                <FolderOpen className="w-3.5 h-3.5 text-amber-400" />
                <span>{workspaceDir}</span>
              </div>
              <div className="pl-4 space-y-0.5">
                {fileNames.map((fname) => {
                  const isActive = fname === currentFile;
                  return (
                    <button
                      key={fname}
                      type="button"
                      onClick={() => setActiveFile(fname)}
                      className={`w-full text-left px-2 py-1 rounded flex items-center gap-2 transition-colors cursor-pointer ${
                        isActive
                          ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/35'
                          : 'text-[#8B949E] hover:text-[#E6EDF3] hover:bg-[#1A1F28]'
                      }`}
                    >
                      <FileCode className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">{fname}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Right Column: Multi-Tab Code Viewer + SDK Bundle Download */}
        <div className="lg:col-span-8 flex flex-col gap-3 min-h-0">
          <div className="rounded-lg bg-[#14171D] border border-[#262A34] flex flex-col flex-1 min-h-0 overflow-hidden">
            <div className="bg-[#11141A] border-b border-[#262A34] px-2 flex items-center justify-between gap-2 shrink-0 overflow-x-auto">
              <div className="flex items-center">
                {fileNames.map((fname) => {
                  const active = fname === currentFile;
                  return (
                    <button
                      key={fname}
                      type="button"
                      onClick={() => setActiveFile(fname)}
                      className={`px-3 py-2 text-xs font-mono border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                        active
                          ? 'border-emerald-400 text-[#E6EDF3] bg-[#14171D]'
                          : 'border-transparent text-[#8B949E] hover:text-[#C9D1D9]'
                      }`}
                    >
                      {fname}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={handleCopy}
                className="px-2 py-1 rounded bg-[#1B2028] hover:bg-[#242B35] border border-[#262A34] text-[11px] font-mono text-[#C9D1D9] flex items-center gap-1 shrink-0 cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="w-3 h-3 text-emerald-400" />
                    <span className="text-emerald-300">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>

            <div className="flex-1 overflow-auto p-3 bg-[#0E1116]">
              <pre className="text-xs font-mono leading-relaxed text-[#E6EDF3]">
                {codeText.split('\n').map((line, i) => {
                  const isComment =
                    line.trim().startsWith('//') || line.trim().startsWith('#');
                  const isInclude =
                    line.trim().startsWith('#include') ||
                    line.trim().startsWith('import ') ||
                    line.trim().startsWith('from ');
                  return (
                    <div key={i} className="flex">
                      <span className="w-8 text-[#485160] select-none text-right pr-3 shrink-0">
                        {i + 1}
                      </span>
                      <span
                        className={
                          isInclude
                            ? 'text-purple-300'
                            : isComment
                            ? 'text-emerald-500/80'
                            : 'text-[#D0D7DE]'
                        }
                      >
                        {line || ' '}
                      </span>
                    </div>
                  );
                })}
              </pre>
            </div>
          </div>

          <div className="rounded-lg bg-[#14171D] border border-[#262A34] p-3 space-y-2.5 shrink-0">
            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-medium text-[#E6EDF3]">
                <Terminal className="w-3.5 h-3.5 text-emerald-400" />
                Generated File Tree &amp; SDK Wrapper Logs
              </span>
              <span className="font-mono text-[11px] text-[#8B949E]">
                {board.soc} • {sdkConfig.sensor} • {sdkConfig.imageFormat}
              </span>
            </div>

            <div className="bg-[#0B0D10] border border-[#262A34] rounded p-2.5 font-mono text-[11px] leading-relaxed space-y-0.5">
              <div className="text-emerald-400">
                [SUCCESS] Generated {fileNames[0]} + compile_tpumlir.sh ({sdkConfig.inputSource})
              </div>
              <div className="text-emerald-400">
                [SUCCESS] Bound {modelName} ({config.inputResolution}) &amp;{' '}
                {comm.mqttEnabled ? `MQTT ${comm.mqttBroker}` : 'local stdout'}
                {comm.uartEnabled ? ` + UART ${comm.uartBaud}` : ''}
              </div>
              <div className="text-cyan-400">
                [INFO] Target {board.name} deployment &amp; Docker TPU-MLIR kit packaged
              </div>
            </div>

            <button
              type="button"
              onClick={handleDownloadZip}
              disabled={zipping}
              className="w-full py-2.5 px-4 rounded-md bg-emerald-500 hover:bg-emerald-400 text-[#07130E] font-semibold text-xs tracking-wide flex items-center justify-center gap-2 transition-colors cursor-pointer disabled:opacity-70"
            >
              <Download className="w-4 h-4" />
              <span>
                {zipping
                  ? 'PACKAGING SDK + TPU-MLIR BUNDLE...'
                  : 'DOWNLOAD SDK BUNDLE (.ZIP)'}
              </span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
