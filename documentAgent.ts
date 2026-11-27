import crypto from "crypto";
import fs from "fs";
import JSZip from "jszip";
import path from "path";
import * as pdfjsLib from "pdfjs-dist/legacy/build/pdf.mjs";
import type {
  CoverageStatus,
  DocumentChunk,
  DocumentFormat,
  DocumentRecord,
  ExtractedTable,
  FailedDocumentUnit,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { vectorStore } from "./services/vectorStore.ts";
import { AgentExecutionTracker, buildComponentContract, newId, utcNow } from "./base.ts";

interface TextItemLike {
  str: string;
  transform: number[];
  hasEOL?: boolean;
  width?: number;
}

export const SUPPORTED_EXTENSIONS = new Set([
  ".pdf",
  ".doc",
  ".docx",
  ".ppt",
  ".pptx",
  ".txt",
  ".md",
  ".csv",
  ".xlsx",
  ".png",
  ".jpg",
  ".jpeg",
]);

function decodeXmlEntities(str: string): string {
  return str
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCodePoint(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(parseInt(dec, 10)));
}

function detectFormat(filename: string): DocumentFormat | null {
  const ext = path.extname(filename).toLowerCase();
  if (ext === ".pdf") return "pdf";
  if (ext === ".doc") return "doc";
  if (ext === ".docx") return "docx";
  if (ext === ".ppt") return "ppt";
  if (ext === ".pptx") return "pptx";
  if (ext === ".txt") return "txt";
  if (ext === ".md") return "md";
  if (ext === ".csv") return "csv";
  if (ext === ".xlsx") return "xlsx";
  if (ext === ".png" || ext === ".jpg" || ext === ".jpeg") return "image";
  return null;
}

function parseCsvRows(raw: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    const next = raw[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === ",") {
        row.push(cell.trim());
        cell = "";
      } else if (ch === "\r" && next === "\n") {
        row.push(cell.trim());
        if (row.some((c) => c.length > 0)) rows.push(row);
        row = [];
        cell = "";
        i++;
      } else if (ch === "\n" || ch === "\r") {
        row.push(cell.trim());
        if (row.some((c) => c.length > 0)) rows.push(row);
        row = [];
        cell = "";
      } else {
        cell += ch;
      }
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell.trim());
    if (row.some((c) => c.length > 0)) rows.push(row);
  }
  return rows;
}

function extractBinaryReadableText(buf: Buffer): string {
  const candidates: string[] = [];
  // Extract UTF-16LE text runs (common in MS Word .doc / .ppt streams)
  const utf16 = buf.toString("utf16le");
  const utf16Matches = utf16.match(/[A-Za-z0-9.,;:'"?!()\-\/\s]{16,}/g) || [];
  for (const m of utf16Matches) {
    const cleaned = m.replace(/\s+/g, " ").trim();
    if (cleaned.length >= 20 && /[a-zA-Z]{3,}/.test(cleaned)) {
      candidates.push(cleaned);
    }
  }
  // Extract ASCII/UTF-8 readable segments
  const ascii = buf.toString("latin1");
  const asciiMatches = ascii.match(/[A-Za-z0-9.,;:'"?!()\-\/ ]{20,}/g) || [];
  for (const m of asciiMatches) {
    const cleaned = m.replace(/\s+/g, " ").trim();
    if (
      cleaned.length >= 24 &&
      /[a-zA-Z]{3,}/.test(cleaned) &&
      !/^(Microsoft|Root Entry|WordDocument|SummaryInformation)/i.test(cleaned)
    ) {
      candidates.push(cleaned);
    }
  }
  return Array.from(new Set(candidates)).join("\n");
}

function computeCoverageStatus(
  totalUnits: number,
  extractedUnits: number,
  chunkCount: number
): { coveragePct: number; coverageStatus: CoverageStatus } {
  if (chunkCount === 0 || extractedUnits === 0) {
    return { coveragePct: 0, coverageStatus: "failed" };
  }
  const safeTotal = Math.max(1, totalUnits);
  const pct = Math.min(100, Math.round((extractedUnits / safeTotal) * 100));
  return {
    coveragePct: pct,
    coverageStatus: pct >= 100 ? "complete" : "partial",
  };
}

export class DocumentIntelligenceAgent {
  static readonly AGENT_ID = "extraction_agent" as const;

  async ingestPdf(params: {
    projectId: string;
    filename: string;
    fileBytes: Buffer;
    collectionId?: string | null;
  }): Promise<DocumentRecord> {
    return this.ingestFile(params);
  }

  async retryDocument(projectId: string, docId: string): Promise<DocumentRecord> {
    const existing = storage.get<DocumentRecord>("documents", docId);
    if (!existing || existing.project_id !== projectId) {
      throw new Error("Document not found in project.");
    }
    if (!existing.stored_filename) {
      throw new Error("Original uploaded file is unavailable; please upload the file again.");
    }
    const storedPath = storage.resolveSafeUploadPath(existing.stored_filename);
    if (!fs.existsSync(storedPath)) {
      throw new Error("Stored file missing on disk; please re-upload the document.");
    }
    const bytes = fs.readFileSync(storedPath);
    // Remove old chunks & record before re-ingesting
    const oldChunks = storage.listByProject<DocumentChunk>("chunks", projectId);
    for (const ch of oldChunks) {
      if (ch.doc_id === docId) {
        storage.delete("chunks", ch.chunk_id);
      }
    }
    storage.delete("documents", docId);

    return this.ingestFile({
      projectId,
      filename: existing.filename,
      fileBytes: bytes,
      collectionId: existing.collection_id,
    });
  }

  async ingestFile(params: {
    projectId: string;
    filename: string;
    fileBytes: Buffer;
    collectionId?: string | null;
  }): Promise<DocumentRecord> {
    const { projectId, filename, fileBytes, collectionId } = params;
    const format = detectFormat(filename);
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      DocumentIntelligenceAgent.AGENT_ID,
      `Extracting structure, content & coverage from ${filename}`
    );

    if (!format) {
      const msg = `Unsupported file format for '${filename}'. Supported: PDF, DOC, DOCX, PPT, PPTX, TXT, MD, CSV, XLSX, PNG, JPG, JPEG.`;
      tracker.fail(DocumentIntelligenceAgent.AGENT_ID, t0, msg);
      throw new Error(msg);
    }

    const sha256 = crypto.createHash("sha256").update(fileBytes).digest("hex");
    const existingDocs = storage.listByProject<DocumentRecord>("documents", projectId);

    for (const d of existingDocs) {
      if (d.sha256 === sha256 && d.status !== "failed") {
        const dupRecord: DocumentRecord = {
          id: newId("doc"),
          project_id: projectId,
          collection_id: collectionId || null,
          filename,
          format,
          sha256,
          file_size_bytes: fileBytes.length,
          page_count: d.page_count || 0,
          total_units: d.total_units || d.page_count || 0,
          extracted_units: 0,
          failed_units: [],
          coverage_pct: 0,
          coverage_status: "duplicate",
          title: d.title || filename,
          author: d.author || "",
          headings: [],
          tables_preview: [],
          status: "duplicate",
          error_message: `Duplicate content detected (matches existing document '${d.filename}').`,
          chunk_count: 0,
          preview_text: "",
          uploaded_at: utcNow(),
        };
        tracker.log(
          DocumentIntelligenceAgent.AGENT_ID,
          `Duplicate file skipped: ${filename} matches ${d.filename}`
        );
        tracker.complete(
          DocumentIntelligenceAgent.AGENT_ID,
          t0,
          `Detected duplicate document: ${filename}`,
          { duplicate_of: d.filename }
        );
        return dupRecord;
      }
    }

    const docId = newId("doc");
    const safeStoredName = `${projectId}_${docId}_${path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, "_")}`;
    const safePath = storage.resolveSafeUploadPath(safeStoredName);
    fs.writeFileSync(safePath, fileBytes);

    try {
      let extracted: {
        title: string;
        author: string;
        totalUnits: number;
        extractedUnits: number;
        failedUnits: FailedDocumentUnit[];
        headings: string[];
        tablesPreview: ExtractedTable[];
        chunks: DocumentChunk[];
        previewText: string;
        failReason?: string;
      };

      if (format === "pdf") {
        extracted = await this.extractPdf(docId, filename, fileBytes, projectId);
      } else if (format === "docx") {
        extracted = await this.extractDocx(docId, filename, fileBytes, projectId);
      } else if (format === "pptx") {
        extracted = await this.extractPptx(docId, filename, fileBytes, projectId);
      } else if (format === "xlsx") {
        extracted = await this.extractXlsx(docId, filename, fileBytes, projectId);
      } else if (format === "csv") {
        extracted = this.extractCsv(docId, filename, fileBytes, projectId);
      } else if (format === "txt" || format === "md") {
        extracted = this.extractTextOrMarkdown(docId, filename, fileBytes, projectId);
      } else if (format === "doc" || format === "ppt") {
        extracted = this.extractLegacyOffice(docId, filename, fileBytes, projectId, format);
      } else {
        extracted = await this.extractImage(docId, filename, fileBytes, projectId);
      }

      const { coveragePct, coverageStatus } = computeCoverageStatus(
        extracted.totalUnits,
        extracted.extractedUnits,
        extracted.chunks.length
      );

      if (extracted.chunks.length === 0) {
        const rec: DocumentRecord = {
          id: docId,
          project_id: projectId,
          collection_id: collectionId || null,
          filename,
          format,
          sha256,
          file_size_bytes: fileBytes.length,
          page_count: extracted.totalUnits,
          total_units: extracted.totalUnits,
          extracted_units: 0,
          failed_units: extracted.failedUnits,
          coverage_pct: 0,
          coverage_status: "failed",
          title: extracted.title || filename,
          author: extracted.author || "",
          headings: [],
          tables_preview: [],
          status: "failed",
          error_message:
            extracted.failReason ||
            "No readable text content could be extracted from this file.",
          chunk_count: 0,
          preview_text: "",
          stored_filename: safeStoredName,
          uploaded_at: utcNow(),
        };
        storage.upsert("documents", docId, rec, projectId);
        tracker.fail(DocumentIntelligenceAgent.AGENT_ID, t0, rec.error_message || "Empty text");
        return rec;
      }

      const partialWarning =
        coverageStatus === "partial"
          ? `Partial coverage (${extracted.extractedUnits}/${extracted.totalUnits} units extracted; ${extracted.failedUnits.length} unit(s) had no readable text).`
          : null;

      const rec: DocumentRecord = {
        id: docId,
        project_id: projectId,
        collection_id: collectionId || null,
        filename,
        format,
        sha256,
        file_size_bytes: fileBytes.length,
        page_count: Math.max(1, extracted.totalUnits),
        total_units: Math.max(1, extracted.totalUnits),
        extracted_units: extracted.extractedUnits,
        failed_units: extracted.failedUnits,
        coverage_pct: coveragePct,
        coverage_status: coverageStatus,
        title: extracted.title || filename,
        author: extracted.author || "",
        headings: extracted.headings.slice(0, 40),
        tables_preview: extracted.tablesPreview.slice(0, 6),
        status: "processed",
        error_message: partialWarning,
        chunk_count: extracted.chunks.length,
        preview_text: extracted.previewText.slice(0, 2200),
        stored_filename: safeStoredName,
        uploaded_at: utcNow(),
      };
      storage.upsert("documents", docId, rec, projectId);
      tracker.log(
        DocumentIntelligenceAgent.AGENT_ID,
        `Extracted ${extracted.extractedUnits}/${extracted.totalUnits} units (${coveragePct}% coverage), ${extracted.chunks.length} chunks, ${extracted.headings.length} headings.`
      );
      const contract = buildComponentContract({
        componentId: DocumentIntelligenceAgent.AGENT_ID,
        projectId,
        documentIds: [docId],
        sourceReferences: extracted.chunks.slice(0, 5).map((c) => ({
          doc_id: c.doc_id,
          doc_name: c.doc_name,
          page_number: c.page_number,
          passage: c.content.slice(0, 200),
        })),
        outputVersion: tracker.nextOutputVersion(DocumentIntelligenceAgent.AGENT_ID),
        validationStatus: coverageStatus === "complete" ? "valid" : "warning",
        validationNotes: partialWarning ? [partialWarning] : [],
      });

      tracker.complete(
        DocumentIntelligenceAgent.AGENT_ID,
        t0,
        `Processed ${filename} (${coveragePct}% coverage, ${extracted.chunks.length} chunks)`,
        {
          doc_id: docId,
          format,
          coverage_pct: coveragePct,
          chunks: extracted.chunks.length,
        },
        contract
      );
      return rec;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const rec: DocumentRecord = {
        id: docId,
        project_id: projectId,
        collection_id: collectionId || null,
        filename,
        format,
        sha256,
        file_size_bytes: fileBytes.length,
        page_count: 0,
        total_units: 0,
        extracted_units: 0,
        failed_units: [{ unit: 1, label: filename, reason: msg }],
        coverage_pct: 0,
        coverage_status: "failed",
        title: filename,
        author: "",
        headings: [],
        tables_preview: [],
        status: "failed",
        error_message: `Extraction error: ${msg}`,
        chunk_count: 0,
        preview_text: "",
        stored_filename: safeStoredName,
        uploaded_at: utcNow(),
      };
      storage.upsert("documents", docId, rec, projectId);
      tracker.fail(DocumentIntelligenceAgent.AGENT_ID, t0, msg);
      return rec;
    }
  }

  private async extractPdf(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string
  ) {
    const loadingTask = pdfjsLib.getDocument({
      data: new Uint8Array(fileBytes),
      useSystemFonts: true,
      verbosity: 0,
    });
    const pdf = await loadingTask.promise;
    try {
      const metaRaw = await pdf.getMetadata().catch(() => null);
      const info = (metaRaw?.info || {}) as Record<string, unknown>;
      const pageCount = pdf.numPages;

      const headings: string[] = [];
      const tablesPreview: ExtractedTable[] = [];
      const chunks: DocumentChunk[] = [];
      const previewParts: string[] = [];
      const failedUnits: FailedDocumentUnit[] = [];
      let extractedUnits = 0;
      let currentSection = "Introduction / Opening";

      for (let pageNum = 1; pageNum <= pageCount; pageNum++) {
        try {
          const page = await pdf.getPage(pageNum);
          const textContent = await page.getTextContent();
          const items = (textContent.items as TextItemLike[]).filter(
            (it) => typeof it.str === "string" && it.str.trim().length > 0
          );

          const sizes = items
            .map((it) => Math.abs(it.transform?.[3] || it.transform?.[0] || 10))
            .filter((s) => s > 0)
            .sort((a, b) => a - b);
          const medianSize = sizes.length > 0 ? sizes[Math.floor(sizes.length / 2)] : 10;

          const lineBuckets = new Map<number, TextItemLike[]>();
          for (const it of items) {
            const y = Math.round((it.transform?.[5] || 0) / 4) * 4;
            const bucket = lineBuckets.get(y) || [];
            bucket.push(it);
            lineBuckets.set(y, bucket);
          }

          const sortedYs = Array.from(lineBuckets.keys()).sort((a, b) => b - a);
          const pageLines: string[] = [];
          const tabularCandidateRows: string[][] = [];

          for (const y of sortedYs) {
            const rowItems = lineBuckets
              .get(y)!
              .sort((a, b) => (a.transform?.[4] || 0) - (b.transform?.[4] || 0));

            const lineText = rowItems.map((it) => it.str.trim()).join(" ").replace(/\s+/g, " ").trim();
            if (!lineText) continue;

            const maxLineSize = Math.max(
              ...rowItems.map((it) => Math.abs(it.transform?.[3] || it.transform?.[0] || 10))
            );
            if (
              maxLineSize >= Math.max(12.2, medianSize * 1.18) &&
              lineText.length >= 3 &&
              lineText.length <= 110 &&
              !/^\d+$/.test(lineText)
            ) {
              if (!headings.includes(lineText)) headings.push(lineText);
              currentSection = lineText;
            }

            const cells: string[] = [];
            let currentCell = "";
            let lastRight = -1;
            for (const it of rowItems) {
              const x = it.transform?.[4] || 0;
              const w = it.width || it.str.length * 4;
              if (lastRight >= 0 && x - lastRight > 22 && currentCell.trim()) {
                cells.push(currentCell.trim());
                currentCell = it.str.trim();
              } else {
                currentCell = currentCell ? `${currentCell} ${it.str.trim()}` : it.str.trim();
              }
              lastRight = x + w;
            }
            if (currentCell.trim()) cells.push(currentCell.trim());
            if (cells.length >= 3 && cells.length <= 8) {
              tabularCandidateRows.push(cells);
            }

            pageLines.push(lineText);
          }

          if (tabularCandidateRows.length >= 2 && tablesPreview.length < 6) {
            tablesPreview.push({
              page_number: pageNum,
              rows: tabularCandidateRows.slice(0, 6),
            });
          }

          const pageText = pageLines.join("\n").trim();
          if (!pageText) {
            failedUnits.push({
              unit: pageNum,
              label: `Page ${pageNum}`,
              reason: "No selectable text found (image-only or blank page).",
            });
            continue;
          }

          extractedUnits++;
          if (previewParts.length < 2) previewParts.push(pageText.slice(0, 1200));

          const splitChunks = DocumentIntelligenceAgent.splitText(pageText, 1400, 180);
          splitChunks.forEach((chunkStr, idx) => {
            const chunk: DocumentChunk = {
              chunk_id: newId("chk"),
              doc_id: docId,
              doc_name: filename,
              page_number: pageNum,
              section_title: currentSection,
              chunk_index: idx,
              content: chunkStr,
              char_count: chunkStr.length,
            };
            chunks.push(chunk);
            storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
          });
        } catch (pageErr) {
          failedUnits.push({
            unit: pageNum,
            label: `Page ${pageNum}`,
            reason: pageErr instanceof Error ? pageErr.message : "Page parse error",
          });
        }
      }

      return {
        title: String(info.Title || filename),
        author: String(info.Author || ""),
        totalUnits: pageCount,
        extractedUnits,
        failedUnits,
        headings,
        tablesPreview,
        chunks,
        previewText: previewParts.join("\n\n"),
        failReason:
          chunks.length === 0
            ? "No selectable text found (scanned image-only PDF requires OCR or upload pages as PNG/JPG)."
            : undefined,
      };
    } finally {
      await pdf.cleanup();
    }
  }

  private async extractDocx(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string
  ) {
    const zip = await JSZip.loadAsync(fileBytes);
    const docXmlFile = zip.file("word/document.xml");
    if (!docXmlFile) {
      throw new Error("Invalid DOCX archive: word/document.xml missing.");
    }
    const xml = await docXmlFile.async("string");
    const headings: string[] = [];
    const tablesPreview: ExtractedTable[] = [];

    // Extract tables if present
    const tableBlocks = xml.match(/<w:tbl[\s\S]*?<\/w:tbl>/g) || [];
    for (const tbl of tableBlocks.slice(0, 4)) {
      const rowsXml = tbl.match(/<w:tr[\s\S]*?<\/w:tr>/g) || [];
      const rows: string[][] = [];
      for (const rXml of rowsXml.slice(0, 6)) {
        const cellMatches = rXml.match(/<w:tc[\s\S]*?<\/w:tc>/g) || [];
        const rowCells = cellMatches.map((cXml) => {
          const texts = (cXml.match(/<w:t[^>]*>([\s\S]*?)<\/w:t>/g) || []).map((t) =>
            decodeXmlEntities(t.replace(/<[^>]+>/g, ""))
          );
          return texts.join(" ").replace(/\s+/g, " ").trim();
        });
        if (rowCells.some(Boolean)) rows.push(rowCells);
      }
      if (rows.length > 0) {
        tablesPreview.push({ page_number: 1, rows });
      }
    }

    const paragraphs = xml.match(/<w:p[\s\S]*?<\/w:p>/g) || [];
    const sections: { title: string; lines: string[] }[] = [];
    let currentSection = "Document Body";
    let currentLines: string[] = [];

    for (const p of paragraphs) {
      const styleMatch = p.match(/<w:pStyle[^>]*w:val="([^"]+)"/);
      const isHeading = styleMatch && /heading|title/i.test(styleMatch[1]);
      const tMatches = p.match(/<w:t[^>]*>([\s\S]*?)<\/w:t>/g) || [];
      const text = tMatches
        .map((t) => decodeXmlEntities(t.replace(/<[^>]+>/g, "")))
        .join("")
        .replace(/\s+/g, " ")
        .trim();
      if (!text) continue;

      if (isHeading && text.length <= 120) {
        if (!headings.includes(text)) headings.push(text);
        if (currentLines.length > 0) {
          sections.push({ title: currentSection, lines: currentLines });
          currentLines = [];
        }
        currentSection = text;
      }
      currentLines.push(text);
    }
    if (currentLines.length > 0) {
      sections.push({ title: currentSection, lines: currentLines });
    }

    const chunks: DocumentChunk[] = [];
    const previewParts: string[] = [];
    let unitIndex = 0;

    for (const sec of sections) {
      const fullText = sec.lines.join("\n").trim();
      if (!fullText) continue;
      unitIndex++;
      if (previewParts.length < 3) previewParts.push(fullText.slice(0, 900));
      const split = DocumentIntelligenceAgent.splitText(fullText, 1400, 180);
      split.forEach((part, idx) => {
        const chunk: DocumentChunk = {
          chunk_id: newId("chk"),
          doc_id: docId,
          doc_name: filename,
          page_number: unitIndex,
          section_title: sec.title,
          chunk_index: idx,
          content: part,
          char_count: part.length,
        };
        chunks.push(chunk);
        storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
      });
    }

    return {
      title: headings[0] || filename,
      author: "",
      totalUnits: Math.max(1, sections.length),
      extractedUnits: unitIndex,
      failedUnits: [],
      headings,
      tablesPreview,
      chunks,
      previewText: previewParts.join("\n\n"),
    };
  }

  private async extractPptx(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string
  ) {
    const zip = await JSZip.loadAsync(fileBytes);
    const slideFiles = Object.keys(zip.files)
      .filter((name) => /^ppt\/slides\/slide\d+\.xml$/i.test(name))
      .sort((a, b) => {
        const na = parseInt(a.match(/slide(\d+)\.xml/i)?.[1] || "0", 10);
        const nb = parseInt(b.match(/slide(\d+)\.xml/i)?.[1] || "0", 10);
        return na - nb;
      });

    if (slideFiles.length === 0) {
      throw new Error("No slides found inside PPTX archive.");
    }

    const headings: string[] = [];
    const chunks: DocumentChunk[] = [];
    const previewParts: string[] = [];
    const failedUnits: FailedDocumentUnit[] = [];
    let extractedUnits = 0;

    for (let i = 0; i < slideFiles.length; i++) {
      const slideNum = i + 1;
      const xml = await zip.file(slideFiles[i])!.async("string");
      const paragraphs = xml.match(/<a:p[\s\S]*?<\/a:p>/g) || [];
      const lines: string[] = [];
      for (const p of paragraphs) {
        const texts = (p.match(/<a:t[^>]*>([\s\S]*?)<\/a:t>/g) || []).map((t) =>
          decodeXmlEntities(t.replace(/<[^>]+>/g, ""))
        );
        const line = texts.join("").replace(/\s+/g, " ").trim();
        if (line) lines.push(line);
      }
      const slideText = lines.join("\n").trim();
      if (!slideText) {
        failedUnits.push({
          unit: slideNum,
          label: `Slide ${slideNum}`,
          reason: "Slide contains no selectable text (image/shape-only).",
        });
        continue;
      }

      extractedUnits++;
      const slideTitle = lines[0]?.slice(0, 100) || `Slide ${slideNum}`;
      if (!headings.includes(slideTitle)) headings.push(slideTitle);
      if (previewParts.length < 3) {
        previewParts.push(`[Slide ${slideNum}] ${slideText.slice(0, 700)}`);
      }

      const split = DocumentIntelligenceAgent.splitText(slideText, 1400, 180);
      split.forEach((part, idx) => {
        const chunk: DocumentChunk = {
          chunk_id: newId("chk"),
          doc_id: docId,
          doc_name: filename,
          page_number: slideNum,
          section_title: slideTitle,
          chunk_index: idx,
          content: part,
          char_count: part.length,
        };
        chunks.push(chunk);
        storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
      });
    }

    return {
      title: headings[0] || filename,
      author: "",
      totalUnits: slideFiles.length,
      extractedUnits,
      failedUnits,
      headings,
      tablesPreview: [],
      chunks,
      previewText: previewParts.join("\n\n"),
      failReason: chunks.length === 0 ? "Slides contain no extractable text." : undefined,
    };
  }

  private async extractXlsx(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string
  ) {
    const zip = await JSZip.loadAsync(fileBytes);
    const sharedStrings: string[] = [];
    const sstFile = zip.file("xl/sharedStrings.xml");
    if (sstFile) {
      const sstXml = await sstFile.async("string");
      const siMatches = sstXml.match(/<si[\s\S]*?<\/si>/g) || [];
      for (const si of siMatches) {
        const tParts = (si.match(/<t[^>]*>([\s\S]*?)<\/t>/g) || []).map((t) =>
          decodeXmlEntities(t.replace(/<[^>]+>/g, ""))
        );
        sharedStrings.push(tParts.join(""));
      }
    }

    const sheetNames: string[] = [];
    const wbFile = zip.file("xl/workbook.xml");
    if (wbFile) {
      const wbXml = await wbFile.async("string");
      const nameMatches = wbXml.match(/<sheet[^>]*name="([^"]+)"/g) || [];
      for (const nm of nameMatches) {
        const m = nm.match(/name="([^"]+)"/);
        if (m) sheetNames.push(decodeXmlEntities(m[1]));
      }
    }

    const sheetFiles = Object.keys(zip.files)
      .filter((name) => /^xl\/worksheets\/sheet\d+\.xml$/i.test(name))
      .sort((a, b) => {
        const na = parseInt(a.match(/sheet(\d+)\.xml/i)?.[1] || "0", 10);
        const nb = parseInt(b.match(/sheet(\d+)\.xml/i)?.[1] || "0", 10);
        return na - nb;
      });

    if (sheetFiles.length === 0) {
      throw new Error("No worksheets found inside XLSX archive.");
    }

    const headings: string[] = [];
    const tablesPreview: ExtractedTable[] = [];
    const chunks: DocumentChunk[] = [];
    const previewParts: string[] = [];
    const failedUnits: FailedDocumentUnit[] = [];
    let extractedUnits = 0;

    for (let i = 0; i < sheetFiles.length; i++) {
      const sheetNum = i + 1;
      const sheetName = sheetNames[i] || `Sheet ${sheetNum}`;
      const xml = await zip.file(sheetFiles[i])!.async("string");
      const rowMatches = xml.match(/<row[\s\S]*?<\/row>/g) || [];
      const tableRows: string[][] = [];
      const rowStrings: string[] = [];

      for (const rXml of rowMatches) {
        const cellMatches = rXml.match(/<c[\s\S]*?<\/c>/g) || [];
        const rowCells: string[] = [];
        for (const cXml of cellMatches) {
          const typeMatch = cXml.match(/t="([^"]+)"/);
          const cellType = typeMatch ? typeMatch[1] : "";
          const vMatch = cXml.match(/<v>([\s\S]*?)<\/v>/);
          const isMatch = cXml.match(/<is>[\s\S]*?<t[^>]*>([\s\S]*?)<\/t>[\s\S]*?<\/is>/);
          let val = "";
          if (cellType === "s" && vMatch) {
            const idx = parseInt(vMatch[1], 10);
            val = sharedStrings[idx] ?? "";
          } else if (isMatch) {
            val = decodeXmlEntities(isMatch[1]);
          } else if (vMatch) {
            val = decodeXmlEntities(vMatch[1]);
          }
          if (val.trim()) rowCells.push(val.trim());
        }
        if (rowCells.length > 0) {
          if (tableRows.length < 6) tableRows.push(rowCells.slice(0, 8));
          rowStrings.push(rowCells.join(" | "));
        }
      }

      if (rowStrings.length === 0) {
        failedUnits.push({
          unit: sheetNum,
          label: sheetName,
          reason: "Worksheet contains no populated cells.",
        });
        continue;
      }

      extractedUnits++;
      headings.push(sheetName);
      if (tablesPreview.length < 6) {
        tablesPreview.push({ page_number: sheetNum, rows: tableRows });
      }
      const sheetText = `Sheet: ${sheetName}\n` + rowStrings.join("\n");
      if (previewParts.length < 2) previewParts.push(sheetText.slice(0, 1000));

      const split = DocumentIntelligenceAgent.splitText(sheetText, 1400, 180);
      split.forEach((part, idx) => {
        const chunk: DocumentChunk = {
          chunk_id: newId("chk"),
          doc_id: docId,
          doc_name: filename,
          page_number: sheetNum,
          section_title: sheetName,
          chunk_index: idx,
          content: part,
          char_count: part.length,
        };
        chunks.push(chunk);
        storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
      });
    }

    return {
      title: filename,
      author: "",
      totalUnits: sheetFiles.length,
      extractedUnits,
      failedUnits,
      headings,
      tablesPreview,
      chunks,
      previewText: previewParts.join("\n\n"),
    };
  }

  private extractCsv(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string
  ) {
    const raw = fileBytes.toString("utf-8").trim();
    const rows = parseCsvRows(raw);
    if (rows.length === 0) {
      return {
        title: filename,
        author: "",
        totalUnits: 1,
        extractedUnits: 0,
        failedUnits: [{ unit: 1, label: "CSV Table", reason: "CSV file is empty." }],
        headings: [],
        tablesPreview: [],
        chunks: [],
        previewText: "",
      };
    }
    const headers = rows[0] || [];
    const lines = rows.map((r) => r.join(" | "));
    const fullText = lines.join("\n");
    const chunks: DocumentChunk[] = [];
    const split = DocumentIntelligenceAgent.splitText(fullText, 1400, 180);
    split.forEach((part, idx) => {
      const chunk: DocumentChunk = {
        chunk_id: newId("chk"),
        doc_id: docId,
        doc_name: filename,
        page_number: idx + 1,
        section_title: headers.slice(0, 4).join(", ") || "Tabular Dataset",
        chunk_index: idx,
        content: part,
        char_count: part.length,
      };
      chunks.push(chunk);
      storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
    });

    return {
      title: filename,
      author: "",
      totalUnits: Math.max(1, chunks.length),
      extractedUnits: chunks.length,
      failedUnits: [],
      headings: headers.slice(0, 15),
      tablesPreview: [{ page_number: 1, rows: rows.slice(0, 6) }],
      chunks,
      previewText: fullText.slice(0, 1800),
    };
  }

  private extractTextOrMarkdown(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string
  ) {
    const raw = fileBytes.toString("utf-8").trim();
    if (!raw) {
      return {
        title: filename,
        author: "",
        totalUnits: 1,
        extractedUnits: 0,
        failedUnits: [{ unit: 1, label: "Document", reason: "Text file is empty." }],
        headings: [],
        tablesPreview: [],
        chunks: [],
        previewText: "",
      };
    }

    const lines = raw.split(/\r?\n/);
    const headings: string[] = [];
    const sections: { title: string; text: string }[] = [];
    let currentTitle = "Opening Section";
    let buffer: string[] = [];

    for (const line of lines) {
      const mdMatch = line.match(/^#{1,4}\s+(.+)$/);
      if (mdMatch) {
        const heading = mdMatch[1].trim();
        if (!headings.includes(heading)) headings.push(heading);
        if (buffer.join("\n").trim()) {
          sections.push({ title: currentTitle, text: buffer.join("\n").trim() });
          buffer = [];
        }
        currentTitle = heading;
      } else {
        buffer.push(line);
      }
    }
    if (buffer.join("\n").trim()) {
      sections.push({ title: currentTitle, text: buffer.join("\n").trim() });
    }

    const chunks: DocumentChunk[] = [];
    let secNum = 0;
    for (const sec of sections) {
      secNum++;
      const split = DocumentIntelligenceAgent.splitText(sec.text, 1400, 180);
      split.forEach((part, idx) => {
        const chunk: DocumentChunk = {
          chunk_id: newId("chk"),
          doc_id: docId,
          doc_name: filename,
          page_number: secNum,
          section_title: sec.title,
          chunk_index: idx,
          content: part,
          char_count: part.length,
        };
        chunks.push(chunk);
        storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
      });
    }

    return {
      title: headings[0] || filename,
      author: "",
      totalUnits: Math.max(1, sections.length),
      extractedUnits: secNum,
      failedUnits: [],
      headings,
      tablesPreview: [],
      chunks,
      previewText: raw.slice(0, 2000),
    };
  }

  private extractLegacyOffice(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string,
    format: "doc" | "ppt"
  ) {
    const text = extractBinaryReadableText(fileBytes);
    const wordCount = text.split(/\s+/).filter(Boolean).length;
    if (wordCount < 15) {
      return {
        title: filename,
        author: "",
        totalUnits: 1,
        extractedUnits: 0,
        failedUnits: [
          {
            unit: 1,
            label: filename,
            reason: `Binary legacy .${format} file could not be reliably decoded; save as .${format}x or .pdf for full structural fidelity.`,
          },
        ],
        headings: [],
        tablesPreview: [],
        chunks: [],
        previewText: "",
        failReason: `Legacy binary .${format} could not be decoded cleanly; please export as .${format}x or .pdf.`,
      };
    }

    const chunks: DocumentChunk[] = [];
    const split = DocumentIntelligenceAgent.splitText(text, 1400, 180);
    split.forEach((part, idx) => {
      const chunk: DocumentChunk = {
        chunk_id: newId("chk"),
        doc_id: docId,
        doc_name: filename,
        page_number: idx + 1,
        section_title: `Legacy ${format.toUpperCase()} Segment ${idx + 1}`,
        chunk_index: idx,
        content: part,
        char_count: part.length,
      };
      chunks.push(chunk);
      storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
    });

    return {
      title: filename,
      author: "",
      totalUnits: Math.max(1, chunks.length),
      extractedUnits: chunks.length,
      failedUnits: [],
      headings: [],
      tablesPreview: [],
      chunks,
      previewText: text.slice(0, 2000),
    };
  }

  private async extractImage(
    docId: string,
    filename: string,
    fileBytes: Buffer,
    projectId: string
  ) {
    if (!geminiService.isConfigured()) {
      return {
        title: filename,
        author: "",
        totalUnits: 1,
        extractedUnits: 0,
        failedUnits: [
          {
            unit: 1,
            label: filename,
            reason: "GEMINI_API_KEY is required to extract text and visual content from images.",
          },
        ],
        headings: [],
        tablesPreview: [],
        chunks: [],
        previewText: "",
        failReason: "GEMINI_API_KEY must be configured to transcribe image uploads.",
      };
    }

    const ext = path.extname(filename).toLowerCase();
    const mimeType = ext === ".png" ? "image/png" : "image/jpeg";
    const text = await geminiService.extractTextFromImage({
      base64Data: fileBytes.toString("base64"),
      mimeType,
      filename,
    });

    if (!text) {
      return {
        title: filename,
        author: "",
        totalUnits: 1,
        extractedUnits: 0,
        failedUnits: [{ unit: 1, label: filename, reason: "No readable text/content detected in image." }],
        headings: [],
        tablesPreview: [],
        chunks: [],
        previewText: "",
      };
    }

    const chunks: DocumentChunk[] = [];
    const split = DocumentIntelligenceAgent.splitText(text, 1400, 180);
    split.forEach((part, idx) => {
      const chunk: DocumentChunk = {
        chunk_id: newId("chk"),
        doc_id: docId,
        doc_name: filename,
        page_number: 1,
        section_title: "Image Transcription",
        chunk_index: idx,
        content: part,
        char_count: part.length,
      };
      chunks.push(chunk);
      storage.upsert("chunks", chunk.chunk_id, chunk, projectId);
    });

    return {
      title: filename,
      author: "",
      totalUnits: 1,
      extractedUnits: 1,
      failedUnits: [],
      headings: ["Visual Transcription"],
      tablesPreview: [],
      chunks,
      previewText: text.slice(0, 2000),
    };
  }

  async indexProjectVectors(projectId: string): Promise<number> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      DocumentIntelligenceAgent.AGENT_ID,
      "Building semantic vector index with Gemini embeddings"
    );
    try {
      const chunks = storage.listByProject<DocumentChunk>("chunks", projectId);
      const docs = storage
        .listByProject<DocumentRecord>("documents", projectId)
        .filter((d) => d.status === "processed");
      const count = await vectorStore.rebuildProjectIndex(projectId, chunks);
      const contract = buildComponentContract({
        componentId: DocumentIntelligenceAgent.AGENT_ID,
        projectId,
        documentIds: docs.map((d) => d.id),
        sourceReferences: chunks.slice(0, 8).map((c) => ({
          doc_id: c.doc_id,
          doc_name: c.doc_name,
          page_number: c.page_number,
          passage: c.content.slice(0, 180),
        })),
        outputVersion: tracker.nextOutputVersion(DocumentIntelligenceAgent.AGENT_ID),
        validationStatus: count > 0 ? "valid" : "warning",
      });
      tracker.complete(
        DocumentIntelligenceAgent.AGENT_ID,
        t0,
        `Extracted & indexed ${count} chunks across ${docs.length} document(s)`,
        { indexed_chunks: count, document_count: docs.length },
        contract
      );
      return count;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(DocumentIntelligenceAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }

  private static splitText(text: string, maxChars = 1400, overlap = 180): string[] {
    if (text.length <= maxChars) return [text];
    const out: string[] = [];
    let start = 0;
    while (start < text.length) {
      let end = Math.min(text.length, start + maxChars);
      if (end < text.length) {
        const minSplit = start + Math.floor(maxChars / 2);
        let splitAt = text.lastIndexOf("\n", end);
        if (splitAt < minSplit) splitAt = text.lastIndexOf(" ", end);
        if (splitAt >= minSplit) end = splitAt;
      }
      const part = text.slice(start, end).trim();
      if (part) out.push(part);
      if (end >= text.length) break;
      start = Math.max(0, end - overlap);
    }
    return out;
  }
}

export const documentAgent = new DocumentIntelligenceAgent();
