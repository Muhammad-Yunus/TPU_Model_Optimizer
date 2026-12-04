import type {
  BoardId,
  BoardSpec,
  CalibDatasetInfo,
  CommConfig,
  LayerEntry,
  LayerPrecision,
  MlirConfig,
  ModelMetadata,
  SdkExportConfig,
  TelemetrySnapshot,
} from '../types/optimizer';

export const BOARDS: Record<BoardId, BoardSpec> = {
  duos: {
    id: 'duos',
    name: 'Milk-V Duo S',
    shortName: 'Milk-V Duo S',
    soc: 'SG2000',
    chipFlag: 'cv181x',
    npuTops: '1.0 TOPS',
    ramMB: 512,
    defaultIonMB: 192,
    cpuArch: 'RISC-V C906 @ 1.0GHz + ARM A53',
    defaultSensor: 'GC2083',
    defaultIp: '192.168.42.1',
    uartDevice: '/dev/ttyS1',
  },
  recamera: {
    id: 'recamera',
    name: 'Seeed reCamera',
    shortName: 'Seeed reCamera',
    soc: 'SG2002',
    chipFlag: 'cv181x',
    npuTops: '1.0 TOPS',
    ramMB: 128,
    defaultIonMB: 64,
    cpuArch: 'RISC-V C906 @ 1.0GHz',
    defaultSensor: 'GC2053',
    defaultIp: '192.168.42.1',
    uartDevice: '/dev/ttyS1',
  },
};

export const PRESET_MODELS: Record<string, ModelMetadata> = {
  yolov8n: {
    id: 'yolov8n',
    fileName: 'yolov8n.onnx',
    modelName: 'yolov8n',
    paramsMillions: 3.2,
    opsetVersion: 17,
    fileSizeMB: 12.4,
    totalNodes: 225,
    hasSiluOps: true,
    isUploaded: false,
    baselineMap: 84.5,
    computeScale: 1.0,
    sourceInputShape: [1, 3, 640, 640],
  },
  yolov8s: {
    id: 'yolov8s',
    fileName: 'yolov8s.onnx',
    modelName: 'yolov8s',
    paramsMillions: 11.2,
    opsetVersion: 17,
    fileSizeMB: 42.8,
    totalNodes: 295,
    hasSiluOps: true,
    isUploaded: false,
    baselineMap: 88.2,
    computeScale: 2.35,
    sourceInputShape: [1, 3, 640, 640],
  },
  yolo11n: {
    id: 'yolo11n',
    fileName: 'yolo11n.onnx',
    modelName: 'yolo11n',
    paramsMillions: 2.6,
    opsetVersion: 17,
    fileSizeMB: 10.2,
    totalNodes: 268,
    hasSiluOps: true,
    isUploaded: false,
    baselineMap: 85.4,
    computeScale: 0.92,
    sourceInputShape: [1, 3, 640, 640],
  },
};

export const INITIAL_LAYERS: LayerEntry[] = [
  {
    id: 'model.0.conv',
    shortLabel: '0',
    operator: 'Conv2d',
    cosineSim: 0.9994,
    baseSqnrDb: 38.4,
    sqnrDb: 38.4,
    sramKB: 142,
    precision: 'INT8',
    scale: 0.0241,
    zeroPoint: -12,
  },
  {
    id: 'model.2.cv1.conv',
    shortLabel: '2',
    operator: 'Conv (C2f)',
    cosineSim: 0.9988,
    baseSqnrDb: 31.4,
    sqnrDb: 31.4,
    sramKB: 184,
    precision: 'INT8',
    scale: 0.0198,
    zeroPoint: -4,
  },
  {
    id: 'model.4.cv2.conv',
    shortLabel: '4',
    operator: 'Conv (C2f)',
    cosineSim: 0.9979,
    baseSqnrDb: 29.2,
    sqnrDb: 29.2,
    sramKB: 210,
    precision: 'INT8',
    scale: 0.0312,
    zeroPoint: 8,
  },
  {
    id: 'model.9.cv2.conv',
    shortLabel: '9',
    operator: 'Conv2d (SPPF)',
    cosineSim: 0.9942,
    baseSqnrDb: 24.6,
    sqnrDb: 24.6,
    sramKB: 256,
    precision: 'INT8',
    scale: 0.0415,
    zeroPoint: -19,
  },
  {
    id: 'model.12.cv1.conv',
    shortLabel: '12',
    operator: 'Conv (C2f)',
    cosineSim: 0.9881,
    baseSqnrDb: 18.6,
    sqnrDb: 18.6,
    sramKB: 412,
    precision: 'INT8',
    scale: 0.0528,
    zeroPoint: -27,
  },
  {
    id: 'model.15.cv1.conv',
    shortLabel: '15',
    operator: 'Conv (Neck)',
    cosineSim: 0.9896,
    baseSqnrDb: 19.4,
    sqnrDb: 19.4,
    sramKB: 328,
    precision: 'INT8',
    scale: 0.0482,
    zeroPoint: 15,
  },
  {
    id: 'model.18.cv2.conv',
    shortLabel: '18',
    operator: 'Conv (C2f)',
    cosineSim: 0.9854,
    baseSqnrDb: 16.4,
    sqnrDb: 16.4,
    sramKB: 412,
    precision: 'INT8',
    scale: 0.0619,
    zeroPoint: -31,
  },
  {
    id: 'model.21.cv1.conv',
    shortLabel: '21',
    operator: 'Conv (Neck)',
    cosineSim: 0.9921,
    baseSqnrDb: 22.8,
    sqnrDb: 22.8,
    sramKB: 284,
    precision: 'INT8',
    scale: 0.0365,
    zeroPoint: 11,
  },
  {
    id: 'model.22.dfl.conv',
    shortLabel: '22.dfl',
    operator: 'Conv (Detect)',
    cosineSim: 0.942,
    baseSqnrDb: 14.2,
    sqnrDb: 14.2,
    sramKB: 512,
    precision: 'INT8',
    scale: 0.0894,
    zeroPoint: -42,
  },
  {
    id: 'model.22.cv3.0',
    shortLabel: '22.cv3',
    operator: 'Conv (Detect)',
    cosineSim: 0.9585,
    baseSqnrDb: 15.8,
    sqnrDb: 15.8,
    sramKB: 296,
    precision: 'INT8',
    scale: 0.0741,
    zeroPoint: 22,
  },
  {
    id: 'model.22.cv2.0',
    shortLabel: '22.cv2',
    operator: 'Conv (Detect)',
    cosineSim: 0.9912,
    baseSqnrDb: 21.3,
    sqnrDb: 21.3,
    sramKB: 244,
    precision: 'INT8',
    scale: 0.0394,
    zeroPoint: -9,
  },
  {
    id: 'model.22.cv3.2',
    shortLabel: '25',
    operator: 'Conv (Detect)',
    cosineSim: 0.9935,
    baseSqnrDb: 24.5,
    sqnrDb: 24.5,
    sramKB: 256,
    precision: 'INT8',
    scale: 0.0318,
    zeroPoint: 6,
  },
];

export function computeEffectiveLayers(
  layers: LayerEntry[],
  config: MlirConfig,
  model: ModelMetadata
): LayerEntry[] {
  const calibBonus =
    config.calibMethod === 'KLD'
      ? 0.0
      : config.calibMethod === 'EMA'
      ? 0.7
      : -1.6;
  const symPenalty = config.quantMode === 'INT8 Symmetric' ? -1.4 : 0.0;
  const prunePenalty = -(config.channelPruning * 0.06);
  const memScale = Math.max(0.75, Math.min(2.4, model.paramsMillions / 3.2));

  return layers.map((layer) => {
    const isAllBf16 = config.quantMode === 'BF16';
    const effectivePrecision: LayerPrecision = isAllBf16
      ? 'BF16'
      : layer.precision;

    let sqnr = layer.baseSqnrDb + calibBonus + symPenalty + prunePenalty;
    if (effectivePrecision === 'BF16') {
      sqnr = Math.max(sqnr + 18.5, 39.2);
    } else if (effectivePrecision === 'CPU') {
      sqnr = 44.5;
    }

    const cosine =
      effectivePrecision === 'BF16' || effectivePrecision === 'CPU'
        ? Math.min(0.9999, layer.cosineSim + (1 - layer.cosineSim) * 0.85)
        : Math.max(
            0.91,
            Math.min(
              0.9998,
              layer.cosineSim + calibBonus * 0.004 + symPenalty * 0.005
            )
          );

    const pruneScale = 1 - config.channelPruning * 0.0075;
    const precMemScale =
      effectivePrecision === 'BF16' ? 1.55 : effectivePrecision === 'CPU' ? 1.8 : 1.0;

    return {
      ...layer,
      precision: effectivePrecision,
      sqnrDb: Number(sqnr.toFixed(1)),
      cosineSim: Number(cosine.toFixed(4)),
      sramKB: Math.round(layer.sramKB * pruneScale * precMemScale * memScale),
    };
  });
}

export function computeTelemetry(
  board: BoardSpec,
  config: MlirConfig,
  layers: LayerEntry[],
  model: ModelMetadata
): TelemetrySnapshot {
  const resMultiplier =
    config.inputResolution === '320x320'
      ? 1.0
      : config.inputResolution === '416x416'
      ? 1.69
      : 4.0;

  const pruneFactor = 1 - (config.channelPruning / 100) * 0.58;
  const bf16Count = layers.filter((l) => l.precision === 'BF16').length;
  const cpuCount = layers.filter((l) => l.precision === 'CPU').length;

  const quantSpeedFactor =
    config.quantMode === 'BF16'
      ? 2.25
      : 1.0 + bf16Count * 0.055 + cpuCount * 0.14;

  const fusionFactor = config.opFusion === 'Disabled' ? 1.24 : 1.0;

  const vpssMs = Number(
    (2.1 * Math.sqrt(resMultiplier) * (board.id === 'duos' ? 0.96 : 1.0)).toFixed(1)
  );
  const tpuMs = Number(
    (
      14.8 *
      (1 / 0.93) *
      model.computeScale *
      resMultiplier *
      pruneFactor *
      quantSpeedFactor *
      fusionFactor
    ).toFixed(1)
  );
  const nmsMs = Number(
    (
      (6.4 + cpuCount * 1.9) *
      (config.inputResolution === '640x640' ? 1.25 : 1.0)
    ).toFixed(1)
  );

  const totalMs = Number((vpssMs + tpuMs + nmsMs).toFixed(1));
  const rawFps = 1000 / totalMs;
  const fps = Number(Math.min(config.fpsLimit, rawFps).toFixed(1));

  const baselineMap = model.baselineMap;
  const lowSqnrUnprotected = layers.filter(
    (l) => l.precision === 'INT8' && l.baseSqnrDb < 20
  ).length;
  const totalLowSqnr = layers.filter((l) => l.baseSqnrDb < 20).length;
  const protectedRatio =
    totalLowSqnr > 0 ? (totalLowSqnr - lowSqnrUnprotected) / totalLowSqnr : 1;

  let int8Drop = 2.4;
  if (config.calibMethod === 'EMA') int8Drop -= 0.3;
  if (config.calibMethod === 'MinMax') int8Drop += 0.9;
  if (config.quantMode === 'INT8 Symmetric') int8Drop += 0.7;
  if (config.quantMode === 'BF16') int8Drop = 0.2;

  const recovered = config.quantMode === 'BF16' ? 0 : protectedRatio * 1.5;
  const pruningDrop = config.channelPruning * 0.085;
  const resBoost =
    config.inputResolution === '640x640'
      ? 1.9
      : config.inputResolution === '416x416'
      ? 0.9
      : 0;

  const quantizedMap = Number(
    Math.min(
      baselineMap + 1.5,
      Math.max(66.0, baselineMap - int8Drop + recovered - pruningDrop + resBoost)
    ).toFixed(1)
  );
  const mapDelta = Number((quantizedMap - baselineMap).toFixed(1));

  const paramRatio = model.paramsMillions / 3.2;
  const modelFileSizeMB = Number(
    (
      (config.quantMode === 'BF16' ? 5.9 : 1.72 + bf16Count * 0.14) *
      paramRatio *
      (1 - config.channelPruning * 0.008)
    ).toFixed(2)
  );

  const weightsMB = Number((modelFileSizeMB * 2.45).toFixed(1));
  const activationsMB = Number(
    (
      14.2 *
      Math.sqrt(paramRatio) *
      resMultiplier *
      (config.quantMode === 'BF16' ? 1.45 : 1.0) *
      (1 - config.channelPruning * 0.005)
    ).toFixed(1)
  );

  const ionBudgetMB = Math.round(
    board.ramMB * (0.35 + (config.ionSramSplit / 100) * 0.45)
  );
  const ionBufferMB = Number(
    (15.6 * (config.inputResolution === '640x640' ? 1.7 : 1.0)).toFixed(1)
  );

  const totalUsedMB = Number(
    (weightsMB + activationsMB + ionBufferMB).toFixed(1)
  );

  const isOomWarning = totalUsedMB > ionBudgetMB * 0.85;
  const isOomCritical =
    totalUsedMB > board.ramMB * 0.72 || totalUsedMB > ionBudgetMB;

  const validationWarnings: string[] = [];
  if (isOomCritical) {
    validationWarnings.push(
      `ION/SRAM allocation (${totalUsedMB} MB) exceeds safe ${board.soc} budget (${ionBudgetMB} MB). Reduce input resolution or enable pruning.`
    );
  } else if (isOomWarning) {
    validationWarnings.push(
      `Memory headroom tight on ${board.shortName} (${totalUsedMB} / ${board.ramMB} MB). Keep ION split balanced.`
    );
  }

  if (config.opFusion === 'Conv_BN_SiLU') {
    validationWarnings.push(
      `SiLU requires LUT approximation on cv181x TPU; Conv_BN_ReLU fusion yields +11% NPU throughput.`
    );
  }

  if (lowSqnrUnprotected > 0 && config.quantMode !== 'BF16') {
    validationWarnings.push(
      `${lowSqnrUnprotected} layer(s) below 20 dB SQNR in INT8. Promote to BF16 in Matrix to recover mAP.`
    );
  }

  const socTempC = Number(
    (
      46.2 +
      (fps / 60) * 5.8 +
      (config.quantMode === 'BF16' ? 3.1 : 0) +
      (board.id === 'recamera' ? 1.4 : 0)
    ).toFixed(1)
  );

  return {
    fps,
    baselineMap,
    quantizedMap,
    mapDelta,
    vpssMs,
    tpuMs,
    nmsMs,
    totalMs,
    weightsMB,
    activationsMB,
    ionBufferMB,
    totalUsedMB,
    ionBudgetMB,
    ramLimitMB: board.ramMB,
    modelFileSizeMB,
    socTempC,
    isOomWarning,
    isOomCritical,
    validationWarnings,
  };
}

export function generateQTableText(
  board: BoardSpec,
  config: MlirConfig,
  layers: LayerEntry[],
  model: ModelMetadata
): string {
  const overrides = layers.filter((l) => l.precision !== 'INT8');
  const lines: string[] = [
    `# TPU-MLIR quantization override table`,
    `# Target: ${board.name} (${board.soc} • --chip ${board.chipFlag})`,
    `# Model: ${model.fileName} (${config.inputResolution})`,
    ``,
    `# Mixed Precision Layer Overrides`,
  ];

  if (overrides.length === 0) {
    lines.push(`# (No overrides — full ${config.quantMode} pipeline)`);
  } else {
    for (const l of overrides) {
      const note =
        l.baseSqnrDb < 20
          ? ` # Force ${l.precision} (Low SQNR: ${l.baseSqnrDb.toFixed(1)} dB)`
          : ` # Manual ${l.precision} override`;
      lines.push(`${l.id.padEnd(24, ' ')} ${l.precision}${note}`);
    }
  }

  lines.push(``);
  lines.push(`# Default quantization fallback`);
  lines.push(
    `default_mode: ${config.quantMode === 'BF16' ? 'BF16' : 'INT8'}`
  );
  lines.push(`calib_method: ${config.calibMethod}`);
  lines.push(
    `asymmetric: ${config.quantMode === 'INT8 Asymmetric' ? 'true' : 'false'}`
  );

  return lines.join('\n');
}

export function parseQTableOverrides(
  text: string,
  currentLayers: LayerEntry[]
): {
  updatedLayers: LayerEntry[];
  matchedCount: number;
  unknownEntries: string[];
} {
  const map = new Map<string, LayerPrecision>();
  const validIds = new Set(currentLayers.map((l) => l.id));
  const unknownEntries: string[] = [];

  for (const rawLine of text.split('\n')) {
    const clean = rawLine.split('#')[0].trim();
    if (!clean || clean.includes(':')) continue;
    const parts = clean.split(/\s+/);
    if (parts.length >= 2) {
      const layerId = parts[0];
      const prec = parts[1].toUpperCase();
      if (prec === 'INT8' || prec === 'BF16' || prec === 'CPU') {
        if (validIds.has(layerId)) {
          map.set(layerId, prec);
        } else {
          unknownEntries.push(layerId);
        }
      }
    }
  }

  const updatedLayers = currentLayers.map((l) => ({
    ...l,
    precision: map.get(l.id) ?? 'INT8',
  }));

  return {
    updatedLayers,
    matchedCount: map.size,
    unknownEntries,
  };
}

export function getModelArtifactName(
  board: BoardSpec,
  config: MlirConfig,
  layers: LayerEntry[],
  model: ModelMetadata
): string {
  const hasMixed =
    layers.some((l) => l.precision === 'BF16') && config.quantMode !== 'BF16';
  const suffix =
    config.quantMode === 'BF16'
      ? 'bf16'
      : hasMixed
      ? 'int8_bf16'
      : 'int8';
  return `${model.modelName}_${board.chipFlag}_${suffix}.cvimodel`;
}

export function generateCompilerLogs(
  board: BoardSpec,
  config: MlirConfig,
  layers: LayerEntry[],
  telemetry: TelemetrySnapshot,
  model: ModelMetadata,
  calib: CalibDatasetInfo
): string[] {
  const [w, h] = config.inputResolution.split('x');
  const qtableName = `qtable_${board.soc.toLowerCase()}.txt`;
  const modelOut = getModelArtifactName(board, config, layers, model);
  const bf16Count = layers.filter((l) => l.precision === 'BF16').length;
  const qFlag =
    config.quantMode === 'BF16'
      ? 'BF16'
      : config.quantMode === 'INT8 Symmetric'
      ? 'INT8 --asymmetric=false'
      : 'INT8 --asymmetric';

  const meanStr = calib.meanRgb.map((v) => v.toFixed(1)).join(',');
  const logs = [
    `[INFO] model_transform.py --model_name ${model.modelName} \\`,
    `       --model_def ${model.fileName} --input_shapes [[1,3,${h},${w}]] \\`,
    `       --mean ${meanStr} --scale 0.0039216,0.0039216,0.0039216 \\`,
    `       --keep_aspect_ratio --pixel_format rgb --mlir ${model.modelName}.mlir`,
    config.channelPruning > 0
      ? `[PLAN] Pre-ONNX pruning target=${config.channelPruning}% (what-if estimate; prune in PyTorch before ONNX export) | fusion=${config.opFusion}`
      : `[PLAN] Target mlir-opt fusion=${config.opFusion} (executed during TPU-MLIR compile)`,
    `[INFO] run_calibration.py ${model.modelName}.mlir --dataset ${calib.isCustom ? './calib_custom' : './calib_coco'} \\`,
    `       --input_num ${calib.sampleCount} --calib_method ${config.calibMethod} -o ${model.modelName}_cali_table`,
  ];

  if (bf16Count > 0 && config.quantMode !== 'BF16') {
    logs.push(
      `[INFO] Applying mixed-precision overrides from ${qtableName} (${bf16Count} BF16 layer(s))`
    );
  }

  logs.push(
    `[INFO] model_deploy.py --mlir ${model.modelName}.mlir --quantize ${qFlag} \\`,
    `       --chip ${board.chipFlag} --calibration_table ${model.modelName}_cali_table \\`,
    bf16Count > 0 && config.quantMode !== 'BF16'
      ? `       --quantize_table ${qtableName} --model ${modelOut}`
      : `       --model ${modelOut}`
  );

  if (telemetry.isOomCritical) {
    logs.push(
      `[WARN] SRAM Arena ${telemetry.totalUsedMB} MB exceeds ${board.name} ION budget (${telemetry.ionBudgetMB} MB)`
    );
  } else {
    logs.push(
      `[OK] Memory checks passed for ${board.name} SRAM Arena (${telemetry.totalUsedMB} / ${board.ramMB} MB)`
    );
  }

  logs.push(
    `[READY] Target plan: ${modelOut} (Est. ${telemetry.modelFileSizeMB} MB • ${telemetry.fps} FPS • mAP ${telemetry.quantizedMap}%)`
  );

  return logs;
}

export function generateCompileKitFiles(
  board: BoardSpec,
  config: MlirConfig,
  layers: LayerEntry[],
  model: ModelMetadata,
  calib: CalibDatasetInfo
): Record<string, string> {
  const [w, h] = config.inputResolution.split('x');
  const qtableName = `qtable_${board.soc.toLowerCase()}.txt`;
  const modelOut = getModelArtifactName(board, config, layers, model);
  const bf16Count = layers.filter((l) => l.precision === 'BF16').length;
  const qFlag =
    config.quantMode === 'BF16'
      ? 'BF16'
      : config.quantMode === 'INT8 Symmetric'
      ? 'INT8'
      : 'INT8 --asymmetric';
  const meanStr = calib.meanRgb.map((v) => v.toFixed(1)).join(',');

  const compileSh = `#!/usr/bin/env bash
set -euo pipefail

# Executable TPU-MLIR compilation script for ${board.name} (${board.soc})
# Run inside sophgo/tpuc_dev:latest Docker container or sourced TPU-MLIR environment

MODEL_NAME="${model.modelName}"
MODEL_DEF="./${model.fileName}"
CALIB_DIR="./calib_images"
QTABLE="./${qtableName}"
OUT_CVIMODEL="${modelOut}"

echo "[1/3] Transforming ONNX -> Top MLIR..."
model_transform.py \\
  --model_name "\${MODEL_NAME}" \\
  --model_def "\${MODEL_DEF}" \\
  --input_shapes "[[1,3,${h},${w}]]" \\
  --mean "${meanStr}" \\
  --scale "0.0039216,0.0039216,0.0039216" \\
  --keep_aspect_ratio \\
  --pixel_format rgb \\
  --mlir "\${MODEL_NAME}.mlir"

echo "[2/3] Running ${config.calibMethod} Calibration (${calib.sampleCount} samples)..."
run_calibration.py "\${MODEL_NAME}.mlir" \\
  --dataset "\${CALIB_DIR}" \\
  --input_num ${calib.sampleCount} \\
  --calib_method ${config.calibMethod} \\
  -o "\${MODEL_NAME}_cali_table"

echo "[3/3] Deploying for Sophon ${board.soc} (--chip ${board.chipFlag})..."
model_deploy.py \\
  --mlir "\${MODEL_NAME}.mlir" \\
  --quantize ${qFlag} \\
  --chip ${board.chipFlag} \\
  --calibration_table "\${MODEL_NAME}_cali_table" \\
${bf16Count > 0 && config.quantMode !== 'BF16' ? `  --quantize_table "\${QTABLE}" \\\n` : ''}  --model "\${OUT_CVIMODEL}"

echo "[DONE] Compiled \${OUT_CVIMODEL} ready to scp root@${board.defaultIp}:/mnt/data/"
`;

  const dockerCmd = `# Build & run inside official Sophon TPU-MLIR Docker container:
docker run --rm -it -v "$PWD:/workspace" -w /workspace sophgo/tpuc_dev:latest bash -c "source /workspace/tpu-mlir/envsetup.sh || true; bash compile_tpumlir.sh"
`;

  const calibList =
    calib.imageNames.length > 0
      ? calib.imageNames.join('\n')
      : '# Place 100-200 representative JPEG/PNG images into ./calib_images/\n';

  return {
    'compile_tpumlir.sh': compileSh,
    [qtableName]: generateQTableText(board, config, layers, model),
    'RUN_WITH_DOCKER.txt': dockerCmd,
    'calib_list.txt': calibList,
  };
}

export function generateSdkFiles(
  board: BoardSpec,
  config: MlirConfig,
  layers: LayerEntry[],
  comm: CommConfig,
  sdkConfig: SdkExportConfig,
  model: ModelMetadata
): Record<string, string> {
  const [resW, resH] = config.inputResolution.split('x');
  const modelName = getModelArtifactName(board, config, layers, model);
  const pixelEnum =
    sdkConfig.imageFormat === 'NV12'
      ? 'PIXEL_FORMAT_NV12'
      : sdkConfig.imageFormat === 'RGB_PLANAR'
      ? 'PIXEL_FORMAT_RGB_888_PLANAR'
      : 'PIXEL_FORMAT_BGR_888';

  const captureCppBlock =
    sdkConfig.inputSource === 'MIPI-CSI Camera'
      ? `    // Initialize MIPI-CSI Video Pipeline (${sdkConfig.sensor} @ ${config.fpsLimit} FPS)`
      : sdkConfig.inputSource === 'RTSP Stream'
      ? `    // Initialize RTSP Network Video Decoder (H.264/H.265 -> VPSS)`
      : `    // Initialize Offline Video Decoder (/mnt/data/input_sample.mp4)`;

  const loopCaptureCpp =
    sdkConfig.inputSource === 'MIPI-CSI Camera'
      ? `        if (Capture_VPSS_Frame(&frame, ${resW}, ${resH}, ${pixelEnum}) != 0) {\n            continue;\n        }`
      : sdkConfig.inputSource === 'RTSP Stream'
      ? `        if (Capture_RTSP_Frame("rtsp://192.168.1.100:554/stream0", &frame, ${resW}, ${resH}) != 0) {\n            continue;\n        }`
      : `        if (Read_VideoFile_Frame("/mnt/data/input_sample.mp4", &frame, ${resW}, ${resH}) != 0) {\n            break;\n        }`;

  const mainCpp = `#include <stdio.h>
#include <iostream>
#include "cvi_tdl.h"
#include "yolo_post.hpp"
${comm.mqttEnabled ? '#include "mqtt_client.h"  // Edge telemetry publisher' : ''}
${comm.uartEnabled ? '#include "uart.h"         // GPIO Serial output' : ''}

int main(int argc, char** argv) {
${captureCppBlock}
    CVI_TDL_Handle_t tdl_handle = NULL;
    CVI_S32 ret = CVI_TDL_CreateHandle(&tdl_handle);
    if (ret != CVI_SUCCESS) {
        fprintf(stderr, "Failed to create CVI_TDL handle: %#x\\n", ret);
        return -1;
    }

    // Load Sophon ${board.soc} (${board.chipFlag}) Compiled TPU Model
    const char* model_path = "/mnt/data/${modelName}";
    ret = CVI_TDL_OpenModel(tdl_handle, CVI_TDL_SUPPORTED_MODEL_YOLOV8_DETECTION, model_path);
    if (ret != CVI_SUCCESS) {
        fprintf(stderr, "Failed to load cvimodel %s\\n", model_path);
        CVI_TDL_DestroyHandle(tdl_handle);
        return -1;
    }

    CVI_TDL_SetModelThreshold(tdl_handle, CVI_TDL_SUPPORTED_MODEL_YOLOV8_DETECTION, ${sdkConfig.confidenceThreshold.toFixed(2)}f);

    // Configure ${board.name} Communication Interfaces
${comm.mqttEnabled ? `    MQTT_Init("${comm.mqttBroker}", ${comm.mqttPort}, "${comm.mqttTopic}");` : '    // MQTT disabled'}
${comm.uartEnabled ? `    UART_Init("${comm.uartDevice}", ${comm.uartBaud}); // ${comm.uartPins}` : '    // UART disabled'}

    VIDEO_FRAME_INFO_S frame;
    cvtdl_object_t obj_meta = {0};

    while (true) {
        // Acquire ${resW}x${resH} ${sdkConfig.imageFormat} frame (${sdkConfig.inputSource})
${loopCaptureCpp}

        // Run NPU Inference on ${board.soc} (${board.npuTops})
        CVI_TDL_Yolov8_Detection(tdl_handle, &frame, &obj_meta);

        // Post-process & Dispatch Detections
        ProcessYoloDetections(&obj_meta, ${sdkConfig.confidenceThreshold.toFixed(2)}f);
${comm.mqttEnabled ? `        MQTT_PublishDetections(&obj_meta, "${comm.mqttTopic}");` : ''}
${comm.uartEnabled ? `        UART_SendPacket(&obj_meta);` : ''}

        CVI_TDL_Free(&obj_meta);
        Release_VPSS_Frame(&frame);
    }

    CVI_TDL_DestroyHandle(tdl_handle);
    return 0;
}`;

  const pyCaptureLine =
    sdkConfig.inputSource === 'MIPI-CSI Camera'
      ? `        # Capture ${sdkConfig.sensor} ${sdkConfig.imageFormat} frame via VPSS`
      : sdkConfig.inputSource === 'RTSP Stream'
      ? `        # Pull frame from RTSP stream (rtsp://192.168.1.100:554/stream0)`
      : `        # Decode frame from /mnt/data/input_sample.mp4`;

  const mainPy = `#!/usr/bin/env python3
"""
${board.name} (${board.soc}) Edge Inference Runner via pymlir / tpu_runtime
Model: ${modelName} (${config.inputResolution})
Input Source: ${sdkConfig.inputSource} (${sdkConfig.sensor} • ${sdkConfig.imageFormat})
"""
import time
import json
import numpy as np
${comm.mqttEnabled ? 'import paho.mqtt.client as mqtt' : ''}
${comm.uartEnabled ? 'import serial' : ''}
from tpu_runtime import ModelRunner

MODEL_PATH = "/mnt/data/${modelName}"
INPUT_SIZE = (${resW}, ${resH})
CONF_THRES = ${sdkConfig.confidenceThreshold.toFixed(2)}

def main():
    runner = ModelRunner(MODEL_PATH, chip="${board.chipFlag}")
${comm.mqttEnabled ? `    client = mqtt.Client()\n    client.connect("${comm.mqttBroker}", ${comm.mqttPort}, 60)` : ''}
${comm.uartEnabled ? `    uart = serial.Serial("${comm.uartDevice}", ${comm.uartBaud}, timeout=0.1)  # ${comm.uartPins}` : ''}

    print(f"[INFO] Loaded {MODEL_PATH} on ${board.soc}")
    while True:
        t0 = time.perf_counter()
${pyCaptureLine}
        frame = np.zeros((1, 3, ${resH}, ${resW}), dtype=np.int8)
        outputs = runner.infer(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        payload = json.dumps({"fps": round(1000.0 / max(dt_ms, 0.1), 1), "detections": len(outputs)})
${comm.mqttEnabled ? `        client.publish("${comm.mqttTopic}", payload)` : ''}
${comm.uartEnabled ? `        uart.write((payload + "\\n").encode())` : ''}

if __name__ == "__main__":
    main()
`;

  const cmakeLists = `cmake_minimum_required(VERSION 3.16)
project(duo_recamera_yolo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Sophon / Cvitek RISC-V Musl Toolchain for ${board.name} (${board.soc})
set(CVI_TDL_ROOT "/opt/sophon/tdl_sdk_${board.chipFlag}")
include_directories(
    \${CMAKE_CURRENT_SOURCE_DIR}
    \${CVI_TDL_ROOT}/include
    \${CVI_TDL_ROOT}/middleware/include
)

link_directories(\${CVI_TDL_ROOT}/lib)

add_executable(yolo_edge_app
    main.cpp
${comm.uartEnabled ? '    uart.cpp' : ''}
)

target_link_libraries(yolo_edge_app
    cvi_tdl
    cviruntime
    cvikernel
    vpss
    ${comm.mqttEnabled ? 'paho-mqtt3c' : ''}
    pthread
)
`;

  const yoloPostHpp = `#pragma once
#include <cstdio>
#include "cvi_tdl.h"

static inline void ProcessYoloDetections(const cvtdl_object_t* meta, float conf_thres) {
    if (!meta || meta->size == 0) return;
    for (uint32_t i = 0; i < meta->size; ++i) {
        const cvtdl_object_info_t& obj = meta->info[i];
        if (obj.bbox.score < conf_thres) continue;
        printf("[DET] cls=%d score=%.2f box=(%.1f, %.1f, %.1f, %.1f)\\n",
               obj.classes, obj.bbox.score,
               obj.bbox.x1, obj.bbox.y1, obj.bbox.x2, obj.bbox.y2);
    }
}
`;

  const uartCpp = `#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <cstdio>
#include "cvi_tdl.h"

static int g_uart_fd = -1;

int UART_Init(const char* dev, int baud) {
    g_uart_fd = open(dev, O_RDWR | O_NOCTTY | O_NDELAY);
    if (g_uart_fd < 0) {
        perror("UART open failed");
        return -1;
    }
    struct termios opts;
    tcgetattr(g_uart_fd, &opts);
    speed_t speed = (baud == 921600) ? B921600 : (baud == 9600) ? B9600 : B115200;
    cfsetispeed(&opts, speed);
    cfsetospeed(&opts, speed);
    opts.c_cflag |= (CLOCAL | CREAD | CS8);
    tcsetattr(g_uart_fd, TCSANOW, &opts);
    return 0;
}

void UART_SendPacket(const cvtdl_object_t* meta) {
    if (g_uart_fd < 0 || !meta) return;
    char buf[128];
    int len = snprintf(buf, sizeof(buf), "{\\"count\\":%u}\\n", meta->size);
    if (len > 0) write(g_uart_fd, buf, len);
}
`;

  const runSh = `#!/bin/sh
# Deploy & Run script for ${board.name} (${board.soc})
set -e

export LD_LIBRARY_PATH=/mnt/system/lib:/opt/sophon/lib:\$LD_LIBRARY_PATH
# Verify ION memory reserve (${board.defaultIonMB}MB target for ${board.soc})
cat /sys/kernel/debug/ion/cvi_carveout_heap_dump/summary 2>/dev/null || true

${
  sdkConfig.sdk === 'cpp_tdl'
    ? `./yolo_edge_app --model /mnt/data/${modelName} --sensor ${sdkConfig.sensor} --fmt ${sdkConfig.imageFormat} --source "${sdkConfig.inputSource}"`
    : `python3 main.py`
}
`;

  const out: Record<string, string> =
    sdkConfig.sdk === 'python_pymlir'
      ? {
          'main.py': mainPy,
          'CMakeLists.txt': cmakeLists,
          'yolo_post.hpp': yoloPostHpp,
          'run.sh': runSh,
        }
      : {
          'main.cpp': mainCpp,
          'CMakeLists.txt': cmakeLists,
          'yolo_post.hpp': yoloPostHpp,
          'run.sh': runSh,
        };

  if (comm.uartEnabled) {
    out['uart.cpp'] = uartCpp;
  }

  return out;
}
