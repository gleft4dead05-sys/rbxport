/**
 * Embedded Gemini DJ assistant panel, opened from the RightRail icon column
 * inside `InfoSlot` (taking the Information / My Tag panel's place).
 */
import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";

import { GeminiIcon, GearIcon } from "@/components/icons";
import { getBackend } from "@/ipc/client";
import type { GeminiMessage, GeminiToolCall, McpStatus } from "@/ipc/types";
import { usePreferencesContext } from "@/store/usePreferences";
import styles from "./GeminiPanel.module.css";

const KEY_STORAGE = "rbxport.gemini.apiKey";
const MODEL_STORAGE = "rbxport.gemini.model";
const DEFAULT_MODEL = "gemini-3.5-flash-lite";

const MODEL_PRESETS = ["gemini-3.5-flash-lite", "gemini-helium", "gemini-2.5-flash"];

const STARTER_PROMPTS = [
  "Give me a quick overview of my library (tracks, BPM range, top genres and keys).",
  "Find 10 tracks around 135–140 BPM that mix harmonically with 8A.",
  "Check for duplicate tracks and missing audio files.",
  "List my playlists and suggest how to organize a 1-hour set.",
];

interface ChatTurn {
  id: number;
  role: "user" | "model";
  text: string;
  toolCalls?: GeminiToolCall[];
  error?: boolean;
}

export interface GeminiPanelProps {
  className?: string | undefined;
}

function readLocal(key: string, fallback: string): string {
  try {
    return window.localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

function writeLocal(key: string, value: string): void {
  try {
    if (value) window.localStorage.setItem(key, value);
    else window.localStorage.removeItem(key);
  } catch {
    // ignore storage errors
  }
}

export function GeminiPanel({ className }: GeminiPanelProps) {
  const { update } = usePreferencesContext();
  const [apiKey, setApiKey] = useState(() => readLocal(KEY_STORAGE, ""));
  const [model, setModel] = useState(() => readLocal(MODEL_STORAGE, DEFAULT_MODEL));
  const [showSettings, setShowSettings] = useState(() => !readLocal(KEY_STORAGE, ""));
  const [mcpStatus, setMcpStatus] = useState<McpStatus | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const nextId = useRef(1);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let active = true;
    let off: (() => void) | undefined;
    void getBackend().then((b) => {
      if (!active) return;
      void b.mcpStatus().then((st) => {
        if (active) setMcpStatus(st);
      }).catch(() => {});
      off = b.onMcpChanged((st) => {
        if (active) setMcpStatus(st);
      });
    });
    return () => {
      active = false;
      off?.();
    };
  }, []);

  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns, busy]);

  const saveApiKey = useCallback((value: string) => {
    setApiKey(value);
    writeLocal(KEY_STORAGE, value.trim());
  }, []);

  const saveModel = useCallback((value: string) => {
    setModel(value);
    writeLocal(MODEL_STORAGE, value.trim() || DEFAULT_MODEL);
  }, []);

  const enableMcp = useCallback(() => {
    update("advanced", { mcpServer: true });
  }, [update]);

  const send = useCallback(async (rawText: string) => {
    const prompt = rawText.trim();
    if (!prompt || busy) return;
    if (!apiKey.trim()) {
      setShowSettings(true);
      return;
    }

    const history: GeminiMessage[] = turns
      .filter((t) => !t.error)
      .map((t) => ({ role: t.role, text: t.text }));

    const userTurn: ChatTurn = { id: nextId.current++, role: "user", text: prompt };
    setTurns((prev) => [...prev, userTurn]);
    setDraft("");
    setBusy(true);

    try {
      const backend = await getBackend();
      const res = await backend.geminiChat({
        apiKey: apiKey.trim(),
        model: model.trim() || DEFAULT_MODEL,
        history,
        prompt,
      });
      setTurns((prev) => [
        ...prev,
        {
          id: nextId.current++,
          role: "model",
          text: res.reply,
          toolCalls: res.toolCalls,
        },
      ]);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setTurns((prev) => [
        ...prev,
        { id: nextId.current++, role: "model", text: msg, error: true },
      ]);
    } finally {
      setBusy(false);
    }
  }, [apiKey, busy, model, turns]);

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void send(draft);
    }
  };

  const mcpRunning = mcpStatus?.running === true;

  return (
    <aside className={className ? `${styles.panel} ${className}` : styles.panel} aria-label="Gemini DJ">
      <header className={styles.header}>
        <div className={styles.titleRow}>
          <GeminiIcon className={styles.brandIcon} />
          <span className={styles.title}>Gemini DJ</span>
          {mcpRunning ? (
            <span className={styles.mcpBadge} title={mcpStatus?.url}>
              <span className={styles.dotOn} />
              Live MCP
            </span>
          ) : (
            <button type="button" className={styles.enableMcp} onClick={enableMcp}>
              Enable MCP
            </button>
          )}
        </div>
        <div className={styles.headerActions}>
          {turns.length > 0 ? (
            <button
              type="button"
              className={styles.textBtn}
              onClick={() => setTurns([])}
              disabled={busy}
            >
              Clear
            </button>
          ) : null}
          <button
            type="button"
            className={styles.iconBtn}
            aria-label="Gemini settings"
            aria-pressed={showSettings}
            onClick={() => setShowSettings((open) => !open)}
          >
            <GearIcon className={styles.gear} />
          </button>
        </div>
      </header>

      {showSettings ? (
        <div className={styles.settings}>
          <label className={styles.field}>
            <span className={styles.label}>Gemini API key</span>
            <input
              type="password"
              className={styles.input}
              placeholder="Paste Google AI Studio key…"
              value={apiKey}
              onChange={(e) => saveApiKey(e.target.value)}
              autoComplete="off"
              spellCheck={false}
            />
          </label>
          <label className={styles.field}>
            <span className={styles.label}>Model</span>
            <input
              type="text"
              className={styles.input}
              list="gemini-model-presets"
              value={model}
              onChange={(e) => saveModel(e.target.value)}
              spellCheck={false}
            />
            <datalist id="gemini-model-presets">
              {MODEL_PRESETS.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
          </label>
          <div className={styles.settingsFooter}>
            <span className={styles.hint}>Stored locally on this PC only.</span>
            {apiKey.trim() ? (
              <button type="button" className={styles.textBtn} onClick={() => setShowSettings(false)}>
                Done
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      <div ref={listRef} className={styles.messages}>
        {turns.length === 0 ? (
          <div className={styles.empty}>
            <div className={styles.emptyTitle}>Ask Gemini about your library</div>
            <div className={styles.emptyHint}>
              {mcpRunning
                ? "Connected to your live rbxport library with live tools (including cues & phrases), Undo, and Library Protection."
                : "Turn on MCP above to let Gemini search and edit your library live."}
            </div>
            <div className={styles.chips}>
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className={styles.chip}
                  onClick={() => void send(prompt)}
                  disabled={busy}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : null}

        {turns.map((turn) => (
          <div
            key={turn.id}
            className={
              turn.error
                ? `${styles.bubble} ${styles.error}`
                : turn.role === "user"
                  ? `${styles.bubble} ${styles.user}`
                  : `${styles.bubble} ${styles.model}`
            }
          >
            {turn.toolCalls && turn.toolCalls.length > 0 ? (
              <div className={styles.toolList}>
                {turn.toolCalls.map((tc, i) => (
                  <details key={`${turn.id}-${i}`} className={styles.toolPill} data-ok={tc.ok ? "" : undefined}>
                    <summary className={styles.toolSummary}>
                      <span>{tc.ok ? "✓" : "!"}</span> {tc.name}
                    </summary>
                    <div className={styles.toolDetail}>
                      <div><code>{tc.args}</code></div>
                      <div className={styles.toolOut}>{tc.summary}</div>
                    </div>
                  </details>
                ))}
              </div>
            ) : null}
            <div className={styles.bubbleText}>{turn.text}</div>
          </div>
        ))}

        {busy ? (
          <div className={`${styles.bubble} ${styles.model} ${styles.thinking}`}>
            Thinking…
          </div>
        ) : null}
      </div>

      <footer className={styles.composer}>
        <textarea
          className={styles.textarea}
          rows={2}
          placeholder={apiKey.trim() ? "Ask Gemini to dig, plan a set, or edit playlists…" : "Add your Gemini API key above to start…"}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          disabled={busy}
        />
        <button
          type="button"
          className={styles.sendBtn}
          disabled={busy || !draft.trim() || !apiKey.trim()}
          onClick={() => void send(draft)}
        >
          Send
        </button>
      </footer>
    </aside>
  );
}
