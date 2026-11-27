import { GoogleGenAI, type Schema } from "@google/genai";

interface StructuredRequest {
  systemInstruction: string;
  prompt: string;
  responseSchema: Schema;
  maxRetries?: number;
}

interface StreamRequest {
  systemInstruction: string;
  prompt: string;
  onDelta: (delta: string) => void;
}

interface ImageRequest { base64Data: string; mimeType: string; filename: string; }

function toJsonSchema(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(toJsonSchema);
  if (!value || typeof value !== "object") return value;
  const source = value as Record<string, unknown>;
  const result: Record<string, unknown> = {};
  for (const [key, item] of Object.entries(source)) {
    if (item === undefined) continue;
    result[key] = key === "type" && typeof item === "string"
      ? item.toLowerCase()
      : toJsonSchema(item);
  }
  return result;
}

class GeminiService {
  private client: GoogleGenAI | undefined;
  private model = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
  isConfigured(): boolean { return Boolean(process.env.GEMINI_API_KEY); }

  private getClient(): GoogleGenAI {
    const key = process.env.GEMINI_API_KEY;
    if (!key) throw new Error("GEMINI_API_KEY is not configured.");
    this.client ??= new GoogleGenAI({ apiKey: key });
    return this.client;
  }

  async generateStructured<T>(request: StructuredRequest): Promise<T> {
    const retries = Math.max(0, Math.min(3, request.maxRetries ?? 1));
    for (let attempt = 0; ; attempt++) {
      try {
        const response = await this.getClient().interactions.create({
          model: this.model,
          input: request.prompt,
          system_instruction: request.systemInstruction,
          response_format: { type: "text", mime_type: "application/json", schema: toJsonSchema(request.responseSchema) as Record<string, unknown> },
        });
        const outputText = response.output_text;
        if (!outputText?.trim()) throw new Error("Gemini returned an empty structured response.");
        try { return JSON.parse(outputText) as T; }
        catch { throw new Error("Gemini returned malformed JSON."); }
      } catch (error) {
        if (attempt >= retries || !this.isRetryable(error)) throw error;
        await new Promise((resolve) => setTimeout(resolve, Math.min(4000, 500 * 2 ** attempt)));
      }
    }
  }

  async streamText(request: StreamRequest): Promise<string> {
    const stream = await this.getClient().interactions.create({
      model: this.model,
      input: request.prompt,
      system_instruction: request.systemInstruction,
      stream: true,
    });
    let text = "";
    for await (const event of stream) {
      const item = event as { type?: string; delta?: string; text?: string };
      if (item.type === "content.delta" || item.type === "text.delta" || item.type === "interaction.output_text.delta") {
        const delta = item.delta ?? item.text ?? "";
        if (delta) { text += delta; request.onDelta(delta); }
      }
    }
    return text;
  }

  async extractTextFromImage(request: ImageRequest): Promise<string> {
    const result = await this.getClient().interactions.create({
      model: this.model,
      input: [{ type: "text", text: `Extract all readable text and visual details from ${request.filename}.` }, { type: "image", data: request.base64Data, mime_type: request.mimeType }],
    });
    if (!result.output_text?.trim()) throw new Error("Gemini returned no text for image extraction.");
    return result.output_text;
  }

  private isRetryable(error: unknown): boolean {
    const status = (error as { status?: number; code?: number })?.status ?? (error as { code?: number })?.code;
    return status === 429 || status === 500 || status === 502 || status === 503 || status === 504 ||
      (error instanceof Error && /timeout|network|fetch failed|socket/i.test(error.message));
  }
}

export const geminiService = new GeminiService();
