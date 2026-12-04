import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import net from "net";
import { execFile } from "child_process";
import { promisify } from "util";
import { fileURLToPath } from "url";
import dotenv from "dotenv";
import { GoogleGenAI, Type } from "@google/genai";

dotenv.config();

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);

function createGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

async function checkBinaryExists(bin: string): Promise<boolean> {
  try {
    await execFileAsync("which", [bin], { timeout: 1000 });
    return true;
  } catch {
    return false;
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  // Serve ONNX Runtime Web WASM & MJS workers directly from Express so Vite dev
  // middleware does not return 404 on `/ort/*.mjs?import` dynamic module fetches.
  app.use(
    "/ort",
    express.static(path.resolve(__dirname, "public/ort"), {
      setHeaders: (res, filePath) => {
        if (filePath.endsWith(".mjs") || filePath.endsWith(".js")) {
          res.setHeader("Content-Type", "application/javascript; charset=utf-8");
        } else if (filePath.endsWith(".wasm")) {
          res.setHeader("Content-Type", "application/wasm");
        }
      },
    })
  );

  app.get("/api/health", (_req, res) => {
    res.json({ ok: true, service: "tpu-model-optimizer" });
  });

  app.get("/api/onnx/kalray-yolov8n", async (_req, res) => {
    try {
      const upstream = await fetch(
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
      );
      if (!upstream.ok) {
        return res.status(upstream.status).json({
          error: `Upstream HuggingFace returned ${upstream.status}`,
        });
      }
      const arrBuf = await upstream.arrayBuffer();
      res.setHeader("Content-Type", "application/octet-stream");
      res.setHeader(
        "Content-Disposition",
        'attachment; filename="yolov8n.onnx"'
      );
      return res.send(Buffer.from(arrBuf));
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "Failed to fetch ONNX model";
      return res.status(502).json({ error: msg });
    }
  });

  app.get("/api/toolchain/status", async (_req, res) => {
    const [hasTpuMlir, hasDocker, hasSsh, hasScp] = await Promise.all([
      checkBinaryExists("model_transform.py"),
      checkBinaryExists("docker"),
      checkBinaryExists("ssh"),
      checkBinaryExists("scp"),
    ]);

    res.json({
      hasTpuMlir,
      hasDocker,
      hasSsh,
      hasScp,
      mode: hasTpuMlir ? "native_tpumlir" : "script_generation",
      platform: process.platform,
    });
  });

  app.post("/api/ssh/probe", async (req, res) => {
    const rawHost = String(req.body?.host ?? "").trim();
    const rawPort = Number(req.body?.port ?? 22);

    // Validate host against strict hostname/IPv4 pattern
    if (!/^[a-zA-Z0-9.-]{1,128}$/.test(rawHost)) {
      return res.status(400).json({
        reachable: false,
        error: "Invalid host IP or hostname format.",
      });
    }
    if (!Number.isInteger(rawPort) || rawPort < 1 || rawPort > 65535) {
      return res.status(400).json({
        reachable: false,
        error: "Port must be an integer between 1 and 65535.",
      });
    }

    const startTime = Date.now();
    const probeResult = await new Promise<{
      reachable: boolean;
      latencyMs: number;
      error?: string;
    }>((resolve) => {
      const socket = new net.Socket();
      let settled = false;

      const finish = (reachable: boolean, error?: string) => {
        if (settled) return;
        settled = true;
        socket.destroy();
        resolve({
          reachable,
          latencyMs: Date.now() - startTime,
          error,
        });
      };

      socket.setTimeout(1400);
      socket.once("connect", () => finish(true));
      socket.once("timeout", () => finish(false, "TCP connection timed out (1400ms)"));
      socket.once("error", (err) => finish(false, err.message));
      socket.connect(rawPort, rawHost);
    });

    res.json(probeResult);
  });

  app.post("/api/assistant", async (req, res) => {
    const ai = createGeminiClient();
    if (!ai) {
      return res.status(503).json({
        error: "GEMINI_API_KEY is not configured in environment secrets.",
      });
    }

    const { message, history = [], context } = req.body ?? {};
    if (!message || typeof message !== "string") {
      return res.status(400).json({ error: "Missing prompt message." });
    }

    const systemInstruction = `You are an embedded Edge-AI & TPU-MLIR optimization specialist integrated inside "TPU Model Optimizer" for Sophon SG200X targets:
- Milk-V Duo S (SG2000, 1.0 TOPS NPU, 512MB RAM, --chip cv181x)
- Seeed Studio reCamera (SG2002, 1.0 TOPS NPU, 128MB RAM, --chip cv181x)

Analyze the user's current hardware target, uploaded/selected YOLO ONNX model, TPU-MLIR parameters, SQNR layer sensitivities, and SRAM/ION memory usage provided in the telemetry context.
Keep replies concise, direct, technically accurate, and under 95 words. Reference exact layer names, exact SQNR dB values, mAP, and SRAM MB figures from the context.
If an optimization action would improve accuracy, memory safety, or FPS, include 1-2 actionable items in the "actions" array with valid actionType values:
- "PROMOTE_LOW_SQNR_BF16": Promotes all layers with SQNR < 20 dB to BF16 in the QTable
- "SET_INPUT_320": Sets input resolution to 320x320 to reduce SRAM/ION pressure and boost FPS
- "SET_INPUT_416": Sets input resolution to 416x416 for balanced detection range
- "ENABLE_PRUNING_15": Sets channel pruning to 15% to lower SRAM footprint
- "SWITCH_DUO_S": Switches target board to Milk-V Duo S (512MB RAM)
- "APPROVE_GATE": Approves the TPU-MLIR compilation gate
- "SET_OP_FUSION_RELU": Switches operator fusion to Conv_BN_ReLU for higher cv181x NPU throughput`;

    const formattedHistory = Array.isArray(history)
      ? history.slice(-6).map((item: { role: string; text: string }) => ({
          role: item.role === "assistant" ? "model" : "user",
          parts: [{ text: String(item.text || "") }],
        }))
      : [];

    const userPromptWithContext = `Current Telemetry & Pipeline Context:
${JSON.stringify(context ?? {}, null, 2)}

Engineer Question:
${message}`;

    try {
      const response = await ai.models.generateContent({
        model: "gemini-4-hydrogen",
        contents: [
          ...formattedHistory,
          { role: "user", parts: [{ text: userPromptWithContext }] },
        ],
        config: {
          systemInstruction,
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              reply: {
                type: Type.STRING,
                description:
                  "Concise, technically accurate response referencing current SQNR, SRAM, mAP, and SG200X metrics.",
              },
              actions: {
                type: Type.ARRAY,
                description:
                  "Optional 1-click actions the user can trigger in the IDE.",
                items: {
                  type: Type.OBJECT,
                  properties: {
                    label: {
                      type: Type.STRING,
                      description: "Short button label, e.g. Promote <20dB to BF16",
                    },
                    actionType: {
                      type: Type.STRING,
                      description:
                        "One of: PROMOTE_LOW_SQNR_BF16, SET_INPUT_320, SET_INPUT_416, ENABLE_PRUNING_15, SWITCH_DUO_S, APPROVE_GATE, SET_OP_FUSION_RELU",
                    },
                  },
                },
              },
            },
          },
        },
      });

      const rawText = (response.text ?? "{}").trim();
      let parsed: {
        reply?: string;
        actions?: Array<{ label: string; actionType: string }>;
      };
      try {
        parsed = JSON.parse(rawText);
      } catch {
        parsed = { reply: rawText || "Analysis complete.", actions: [] };
      }

      return res.json({
        reply: parsed.reply ?? "Analysis complete.",
        actions: Array.isArray(parsed.actions) ? parsed.actions : [],
      });
    } catch (err: unknown) {
      const errMsg =
        err instanceof Error ? err.message : "Failed to query Gemini API.";
      console.error("Gemini API error:", errMsg);
      return res.status(500).json({
        error: errMsg,
      });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR !== "true",
      },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("/{*path}", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`TPU Model Optimizer running on http://localhost:${PORT}`);
  });
}

startServer();
