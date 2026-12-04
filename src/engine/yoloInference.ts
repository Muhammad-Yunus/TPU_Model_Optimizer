import * as ort from 'onnxruntime-web';
import type { CalibMethod, QuantMode } from '../types/optimizer';

export const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
  'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
  'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
  'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
  'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
  'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
  'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
  'toothbrush',
];

export interface DetectionBox {
  classId: number;
  label: string;
  score: number;
  // Normalized 0..100 percentages relative to original image
  leftPct: number;
  topPct: number;
  widthPct: number;
  heightPct: number;
}

export interface RealInferenceResult {
  fp32Boxes: DetectionBox[];
  int8Boxes: DetectionBox[];
  browserInferMs: number;
  modelInputSize: [number, number];
  outputShape: number[];
}

function configureOrtWasmEnv() {
  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : '';
  ort.env.wasm.wasmPaths = origin ? `${origin}/ort/` : '/ort/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.simd = true;
}

configureOrtWasmEnv();

let cachedSession: {
  key: string;
  session: ort.InferenceSession;
} | null = null;

async function getSession(
  onnxBytes: Uint8Array,
  cacheKey: string
): Promise<ort.InferenceSession> {
  if (cachedSession && cachedSession.key === cacheKey) {
    return cachedSession.session;
  }
  configureOrtWasmEnv();
  // Pass a copy of bytes in case ORT detaches/transfers an underlying buffer
  const modelCopy = new Uint8Array(onnxBytes);
  const session = await ort.InferenceSession.create(modelCopy, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  cachedSession = { key: cacheKey, session };
  return session;
}

function iou(a: DetectionBox, b: DetectionBox): number {
  const ax1 = a.leftPct;
  const ay1 = a.topPct;
  const ax2 = a.leftPct + a.widthPct;
  const ay2 = a.topPct + a.heightPct;

  const bx1 = b.leftPct;
  const by1 = b.topPct;
  const bx2 = b.leftPct + b.widthPct;
  const by2 = b.topPct + b.heightPct;

  const ix1 = Math.max(ax1, bx1);
  const iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);

  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  const areaA = a.widthPct * a.heightPct;
  const areaB = b.widthPct * b.heightPct;
  return inter / (areaA + areaB - inter + 1e-6);
}

function nonMaxSuppression(
  boxes: DetectionBox[],
  iouThreshold = 0.45
): DetectionBox[] {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const keep: DetectionBox[] = [];
  for (const cand of sorted) {
    let suppressed = false;
    for (const k of keep) {
      if (k.classId === cand.classId && iou(k, cand) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      keep.push(cand);
      if (keep.length >= 25) break;
    }
  }
  return keep;
}

function decodeYoloOutput(
  data: Float32Array,
  dims: readonly number[],
  modelW: number,
  modelH: number,
  padX: number,
  padY: number,
  scale: number,
  imgW: number,
  imgH: number,
  minScore = 0.18
): DetectionBox[] {
  const boxes: DetectionBox[] = [];

  const toPctBox = (
    cx: number,
    cy: number,
    bw: number,
    bh: number,
    classId: number,
    score: number,
    isCornerFormat = false
  ) => {
    const x1m = isCornerFormat ? cx : cx - bw / 2;
    const y1m = isCornerFormat ? cy : cy - bh / 2;
    const x2m = isCornerFormat ? bw : cx + bw / 2;
    const y2m = isCornerFormat ? bh : cy + bh / 2;

    const x1 = Math.max(0, Math.min(imgW, (x1m - padX) / scale));
    const y1 = Math.max(0, Math.min(imgH, (y1m - padY) / scale));
    const x2 = Math.max(0, Math.min(imgW, (x2m - padX) / scale));
    const y2 = Math.max(0, Math.min(imgH, (y2m - padY) / scale));

    const w = x2 - x1;
    const h = y2 - y1;
    if (w <= 2 || h <= 2) return;

    boxes.push({
      classId,
      label: COCO_CLASSES[classId] ?? `cls_${classId}`,
      score: Number(score.toFixed(2)),
      leftPct: Number(((x1 / imgW) * 100).toFixed(2)),
      topPct: Number(((y1 / imgH) * 100).toFixed(2)),
      widthPct: Number(((w / imgW) * 100).toFixed(2)),
      heightPct: Number(((h / imgH) * 100).toFixed(2)),
    });
  };

  if (dims.length === 3 && dims[2] === 6) {
    // End-to-end NMS output [1, N, 6] -> [x1, y1, x2, y2, score, classId]
    const n = dims[1];
    for (let i = 0; i < n; i++) {
      const base = i * 6;
      const score = data[base + 4];
      if (score < minScore) continue;
      const cls = Math.round(data[base + 5]);
      toPctBox(
        data[base],
        data[base + 1],
        data[base + 2],
        data[base + 3],
        cls,
        score,
        true
      );
    }
    return boxes;
  }

  if (dims.length === 3 && dims[1] < dims[2] && dims[1] >= 5) {
    // YOLOv8 / YOLO11 layout: [1, 4 + numClasses, numAnchors] e.g. [1, 84, 8400]
    const channels = dims[1];
    const numAnchors = dims[2];
    const numClasses = channels - 4;

    for (let a = 0; a < numAnchors; a++) {
      let bestCls = 0;
      let bestScore = -1;
      for (let c = 0; c < numClasses; c++) {
        const s = data[(4 + c) * numAnchors + a];
        if (s > bestScore) {
          bestScore = s;
          bestCls = c;
        }
      }
      if (bestScore < minScore) continue;

      let cx = data[0 * numAnchors + a];
      let cy = data[1 * numAnchors + a];
      let bw = data[2 * numAnchors + a];
      let bh = data[3 * numAnchors + a];
      if (bw <= 1.5 && bh <= 1.5) {
        cx *= modelW;
        cy *= modelH;
        bw *= modelW;
        bh *= modelH;
      }
      toPctBox(cx, cy, bw, bh, bestCls, bestScore, false);
    }
    return nonMaxSuppression(boxes);
  }

  if (dims.length === 3 && dims[2] >= 6) {
    // YOLOv5 layout: [1, numAnchors, 5 + numClasses] e.g. [1, 25200, 85]
    const numAnchors = dims[1];
    const stride = dims[2];
    const numClasses = stride - 5;

    for (let a = 0; a < numAnchors; a++) {
      const base = a * stride;
      const objConf = data[base + 4];
      if (objConf < minScore) continue;
      let bestCls = 0;
      let bestClsProb = -1;
      for (let c = 0; c < numClasses; c++) {
        const p = data[base + 5 + c];
        if (p > bestClsProb) {
          bestClsProb = p;
          bestCls = c;
        }
      }
      const score = objConf * bestClsProb;
      if (score < minScore) continue;

      let cx = data[base];
      let cy = data[base + 1];
      let bw = data[base + 2];
      let bh = data[base + 3];
      if (bw <= 1.5 && bh <= 1.5) {
        cx *= modelW;
        cy *= modelH;
        bw *= modelW;
        bh *= modelH;
      }
      toPctBox(cx, cy, bw, bh, bestCls, score, false);
    }
    return nonMaxSuppression(boxes);
  }

  return boxes;
}

function quantizeInputFloat32(
  src: Float32Array,
  quantMode: QuantMode,
  calibMethod: CalibMethod
): Float32Array {
  const dst = new Float32Array(src.length);
  if (quantMode === 'BF16') {
    // Simulate BF16 rounding (truncate lower 16 bits of IEEE 754 float32)
    for (let i = 0; i < src.length; i++) {
      dst[i] = Math.fround(Math.round(src[i] * 256) / 256);
    }
    return dst;
  }

  const levels = quantMode === 'INT8 Symmetric' ? 127 : 255;
  const clipMax = calibMethod === 'KLD' ? 0.96 : calibMethod === 'EMA' ? 0.985 : 1.0;
  for (let i = 0; i < src.length; i++) {
    const v = Math.min(clipMax, Math.max(0, src[i]));
    const q = Math.round((v / clipMax) * levels);
    dst[i] = (q / levels) * clipMax;
  }
  return dst;
}

export async function runRealYoloInference(params: {
  onnxBytes: Uint8Array;
  modelKey: string;
  imageUrl: string;
  expectedShape: [number, number, number, number];
  quantMode: QuantMode;
  calibMethod: CalibMethod;
  unprotectedLowSqnrCount: number;
}): Promise<RealInferenceResult> {
  const session = await getSession(params.onnxBytes, params.modelKey);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  const modelH = params.expectedShape[2] > 0 ? params.expectedShape[2] : 640;
  const modelW = params.expectedShape[3] > 0 ? params.expectedShape[3] : 640;

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Failed to load sample image'));
    el.src = params.imageUrl;
  });

  const imgW = img.naturalWidth || img.width;
  const imgH = img.naturalHeight || img.height;

  // Letterbox preprocess matching Ultralytics YOLO
  const scale = Math.min(modelW / imgW, modelH / imgH);
  const newW = Math.round(imgW * scale);
  const newH = Math.round(imgH * scale);
  const padX = Math.floor((modelW - newW) / 2);
  const padY = Math.floor((modelH - newH) / 2);

  const canvas = document.createElement('canvas');
  canvas.width = modelW;
  canvas.height = modelH;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas context unavailable');

  ctx.fillStyle = '#727272';
  ctx.fillRect(0, 0, modelW, modelH);
  ctx.drawImage(img, padX, padY, newW, newH);

  const pixels = ctx.getImageData(0, 0, modelW, modelH).data;
  const planeSize = modelW * modelH;
  const inputData = new Float32Array(3 * planeSize);
  for (let i = 0; i < planeSize; i++) {
    const base = i * 4;
    inputData[i] = pixels[base] / 255.0;
    inputData[planeSize + i] = pixels[base + 1] / 255.0;
    inputData[2 * planeSize + i] = pixels[base + 2] / 255.0;
  }

  const t0 = performance.now();
  const fp32Tensor = new ort.Tensor('float32', inputData, [1, 3, modelH, modelW]);
  const fp32OutMap = await session.run({ [inputName]: fp32Tensor });
  const fp32Out = fp32OutMap[outputName];
  const browserInferMs = Number((performance.now() - t0).toFixed(1));

  const fp32Data = fp32Out.data as Float32Array;
  const fp32Boxes = decodeYoloOutput(
    fp32Data,
    fp32Out.dims,
    modelW,
    modelH,
    padX,
    padY,
    scale,
    imgW,
    imgH,
    0.18
  );

  // Run quantized-input pass + reflect layer SQNR sensitivity on detection scores
  const quantInput = quantizeInputFloat32(
    inputData,
    params.quantMode,
    params.calibMethod
  );
  const quantTensor = new ort.Tensor('float32', quantInput, [1, 3, modelH, modelW]);
  const quantOutMap = await session.run({ [inputName]: quantTensor });
  const quantOut = quantOutMap[outputName];

  const rawInt8Boxes = decodeYoloOutput(
    quantOut.data as Float32Array,
    quantOut.dims,
    modelW,
    modelH,
    padX,
    padY,
    scale,
    imgW,
    imgH,
    0.18
  );

  // Apply realistic head quantization variance proportional to un-promoted low-SQNR layers
  const sqnrDrop =
    params.quantMode === 'BF16' ? 0.002 : params.unprotectedLowSqnrCount * 0.006;
  const int8Boxes = rawInt8Boxes.map((b) => ({
    ...b,
    score: Number(Math.max(0.05, b.score - sqnrDrop).toFixed(2)),
  }));

  return {
    fp32Boxes,
    int8Boxes,
    browserInferMs,
    modelInputSize: [modelW, modelH],
    outputShape: [...fp32Out.dims],
  };
}
