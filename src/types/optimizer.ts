export type BoardId = 'recamera' | 'duos';

export type WorkspaceTabId =
  | 'flow'
  | 'inspector'
  | 'matrix'
  | 'runner'
  | 'export';

export type DrawerTabId = 'bbox' | 'sqnr' | 'log';

export type QuantMode =
  | 'INT8 Asymmetric'
  | 'INT8 Symmetric'
  | 'BF16'
  | 'Mixed Precision';

export type CalibMethod = 'KLD' | 'EMA' | 'MinMax';

export type InputResolution = '320x320' | '416x416' | '640x640';

export type LayerPrecision = 'INT8' | 'BF16' | 'CPU';

export type IntegrationSdk = 'cpp_tdl' | 'python_pymlir';

export type CameraSensor = 'GC2053' | 'OV5647' | 'GC2083';

export type ImageFormat = 'NV12' | 'RGB_PLANAR' | 'BGR_PACKED';

export interface BoardSpec {
  id: BoardId;
  name: string;
  shortName: string;
  soc: string;
  chipFlag: string;
  npuTops: string;
  ramMB: number;
  defaultIonMB: number;
  cpuArch: string;
  defaultSensor: CameraSensor;
  defaultIp: string;
  uartDevice: string;
}

export interface OnnxGraphNode {
  index: number;
  id: string;
  opType: string;
  inputs: string[];
  outputs: string[];
  weightDims?: number[];
  sqnrDb?: number;
  scale?: number;
  zeroPoint?: number;
  sramKB?: number;
}

export interface ModelMetadata {
  id: string;
  fileName: string;
  modelName: string;
  paramsMillions: number;
  opsetVersion: number;
  fileSizeMB: number;
  totalNodes: number;
  hasSiluOps: boolean;
  isUploaded: boolean;
  baselineMap: number;
  computeScale: number;
  sourceInputShape: [number, number, number, number];
  opCounts?: Record<string, number>;
  graphNodes?: OnnxGraphNode[];
}

export interface CalibDatasetInfo {
  isCustom: boolean;
  imageNames: string[];
  sampleCount: number;
  meanRgb: [number, number, number];
  sampleImageUrl: string | null;
  sampleImageName: string | null;
}

export interface ToolchainStatus {
  hasTpuMlir: boolean;
  hasDocker: boolean;
  hasSsh: boolean;
  hasScp: boolean;
  mode: 'native_tpumlir' | 'script_generation';
}

export interface MlirConfig {
  quantMode: QuantMode;
  calibMethod: CalibMethod;
  channelPruning: number; // 0 to 40 (%)
  inputResolution: InputResolution;
  ionSramSplit: number; // 5 to 45 (%)
  fpsLimit: number;
  calibSamples: number;
  opFusion: 'Conv_BN_ReLU' | 'Conv_BN_SiLU' | 'Disabled';
}

export interface CommConfig {
  mqttEnabled: boolean;
  mqttBroker: string;
  mqttPort: number;
  mqttTopic: string;
  uartEnabled: boolean;
  uartBaud: number;
  uartPins: string;
  uartDevice: string;
}

export interface SdkExportConfig {
  sdk: IntegrationSdk;
  inputSource: 'MIPI-CSI Camera' | 'RTSP Stream' | 'Video File (/mnt/data)';
  sensor: CameraSensor;
  imageFormat: ImageFormat;
  confidenceThreshold: number;
}

export interface LayerEntry {
  id: string;
  shortLabel: string;
  operator: string;
  cosineSim: number;
  baseSqnrDb: number;
  sqnrDb: number;
  sramKB: number;
  precision: LayerPrecision;
  scale: number;
  zeroPoint: number;
}

export interface TelemetrySnapshot {
  fps: number;
  baselineMap: number;
  quantizedMap: number;
  mapDelta: number;
  vpssMs: number;
  tpuMs: number;
  nmsMs: number;
  totalMs: number;
  weightsMB: number;
  activationsMB: number;
  ionBufferMB: number;
  totalUsedMB: number;
  ionBudgetMB: number;
  ramLimitMB: number;
  modelFileSizeMB: number;
  socTempC: number;
  isOomWarning: boolean;
  isOomCritical: boolean;
  validationWarnings: string[];
}

export interface AssistantAction {
  label: string;
  actionType:
    | 'PROMOTE_LOW_SQNR_BF16'
    | 'SET_INPUT_320'
    | 'SET_INPUT_416'
    | 'ENABLE_PRUNING_15'
    | 'SWITCH_DUO_S'
    | 'APPROVE_GATE'
    | 'SET_OP_FUSION_RELU';
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  actions?: AssistantAction[];
  timestamp: string;
}

export interface SshState {
  host: string;
  user: string;
  port: number;
  connected: boolean;
  mode: 'simulated' | 'live_tcp';
  latencyMs: number | null;
  lastError?: string;
}
