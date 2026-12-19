import { Plugin } from "@opencode/plugin"
import { appendFileSync } from "node:fs"

const LOG = "C:\\AI\\logs_guardrails.txt"
const LINK_AGENTS = new Set(["personal"]) // post-filtro de enlaces solo donde no se genera codigo
const FLAG = "[enlace no verificado]"
const TLD = "com|es|org|net|gob|mx|edu|gov|io|dev|app|ai|info|biz|tv|de|fr|it|pt|co|uk|ar|cl|pe|ve|uy|ec|bo|py|cr|do|gt|hn|ni|pa|sv"
const URL_SRC =
  "(?:https?:\\/\\/[^\\s<>\"'`()\\[\\]{}]+|(?<![\\w@./-])(?:www\\.)?(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\\.)+(?:" +
  TLD +
  ")(?![a-z0-9-])(?:\\/[^\\s<>\"'`()\\[\\]{}]*)?)"

function log(msg: string) {
  try {
    appendFileSync(LOG, new Date().toISOString() + " " + msg + "\n")
  } catch {}
}

function newUrlRegex(): RegExp {
  return new RegExp(URL_SRC, "gi")
}

function cleanUrl(s: string): string {
  return s.replace(/[.,;:!?»”"'`]+$/g, "")
}

function hostOf(core: string): string | null {
  try {
    const u = new URL(/^[a-z]+:\/\//i.test(core) ? core : "http://" + core)
    return u.hostname.toLowerCase().replace(/^www\./, "")
  } catch {
    return null
  }
}

type UrlPolicy = { urls: Set<string>; hosts: Set<string>; sessionID: string }

function buildUrlPolicy(requestBodyText: string, sessionID: string): UrlPolicy {
  const urls = new Set<string>()
  const hosts = new Set<string>()
  let text = requestBodyText
  try {
    const obj = JSON.parse(requestBodyText)
    text = JSON.stringify(obj.messages ?? obj)
  } catch {}
  for (const m of text.matchAll(newUrlRegex())) {
    const core = cleanUrl(m[0]).toLowerCase()
    if (!core) continue
    urls.add(core)
    const h = hostOf(core)
    if (h) hosts.add(h)
  }
  return { urls, hosts, sessionID }
}

// --------------------------------------------------------------------------- //
// Guardrails de shell
// --------------------------------------------------------------------------- //
type Decision = { effect: "allow" | "ask" | "deny"; reason: string }

const NEVER_RULES: [RegExp, string][] = [
  [/\b(?:format-volume|clear-disk|remove-partition|initialize-disk|diskpart|bcdedit|cipher\s+\/w|vssadmin\s+delete|wbadmin\s+delete|wevtutil\s+cl|shutdown|restart-computer|stop-computer)\b/i, "comando potencialmente catastrófico para el sistema"],
  [/\bformat\s+[a-z]:/i, "formateo de unidad"],
  [/\breg\s+delete\s+["']?hklm\b|\breg\s+delete\s+["']?hkcu\\software\\microsoft\\windows\\currentversion\\run\b/i, "borrado de claves críticas del registro"],
  [/\bnet\s+localgroup\s+["']?administrators["']?\b[^\n]*\/add\b/i, "alta en el grupo de administradores"],
  [/\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:\/|~|\$home|[a-z]:[\\\/]?(?:\s|$)|\*)/i, "borrado recursivo de raíz, disco o usuario"],
  [/\b(?:del|erase|rd|rmdir)\b[^\n]*\/s\b[^\n]*(?:[a-z]:[\\\/]?(?:\s|$)|\*|windows\b|program files)/i, "borrado recursivo masivo"],
  [/\bremove-item\b[^\n]*-recurse[^\n]*(?:["']?[a-z]:[\\\/]?["']?(?:\s|$)|\bwindows\b|\bprogram files\b|\buserprofile\b|["']?[a-z]:\\users\\[^\\\s"'`]+\\?["']?(?:\s|$))/i, "borrado recursivo de ruta crítica"],
  [/\b(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n]*\|\s*(?:sh|bash|zsh|iex|invoke-expression|powershell|pwsh)\b/i, "descarga ejecutada directamente"],
  [/:\s*\(\s*\)\s*\{.*:\s*\|/, "fork bomb"],
]

const ASK_RULES: [RegExp, string][] = [
  [/\bgit\s+(?:push|pull|fetch|reset\s+--hard|clean\s+-[a-z]*f|branch\s+-D|stash\s+(?:drop|clear)|rebase|checkout|switch|restore|merge|cherry-pick|remote\s+(?:add|remove|set-url)|submodule|filter-branch|gc)\b/i, "operación git que modifica historial, rama o red"],
  [/\b(?:remove-item|ri|del|erase|rmdir|rd|rm)\b/i, "borrado de archivos"],
  [/\b(?:move-item|mv|rename-item|ren)\b/i, "mover o renombrar archivos"],
  [/\b(?:set-content|add-content|out-file|clear-content|set-item|new-item|sc|set-acl|icacls|takeown)\b/i, "modificación de archivos o permisos desde shell"],
  [/\b(?:stop-process|kill|taskkill|start-process|new-service|set-service|stop-service|restart-service|schtasks|set-executionpolicy|setx|enable-psremoting|winrm|reg\s+(?:add|delete|import)|set-itemproperty|new-itemproperty|remove-itemproperty|net\s+user|net\s+localgroup|wmic)\b/i, "cambio de sistema, servicios, procesos o registro"],
  [/\b(?:pip|pip3)\s+(?:install|uninstall)\b|\bpython\w*\s+-m\s+pip\s+(?:install|uninstall)\b|\b(?:npm|pnpm|yarn)\s+(?:install|i|ci|uninstall|remove|publish|add|update)\b|\bnpx\s+(?!tsc\b|eslint\b|prettier\b)\S+|\bcomposer\s+(?:require|remove|update|install|create-project)\b|\b(?:winget|choco|scoop|apt|apt-get|brew|curl|wget|scp|sftp|ssh|nc|ncat|telnet)\b|\b(?:iwr|irm|invoke-webrequest|invoke-restmethod|start-bitstransfer)\b/i, "instalación, red o descarga"],
  [/\b(?:invoke-expression|iex|eval)\b|\b(?:python|python3|py|node|php|ruby|perl)\b[^\n]*\s(?:-c|-e|-r)\b/i, "ejecución de código en línea o evaluación dinámica"],
  [/\bpowershell(?:\.exe)?\b|\bpwsh(?:\.exe)?\b|\bcmd(?:\.exe)?\s+\/c\b/i, "subproceso de shell"],
  [/\b(?:chmod|chown|ln\s+-s|mount|umount|systemctl|service\s+\w+\s+(?:start|stop|restart))\b/i, "cambio de sistema"],
]

function isSafeGit(low: string): boolean {
  if (/^git(?:\.exe)?\s+branch\b/.test(low) && /\s-(?:d|m|c)\b|--delete|--move|--copy/i.test(low)) return false
  return (
    /^git(?:\.exe)?\s+(?:status|diff|log|show|rev-parse|ls-files|blame|describe|shortlog|reflog|branch|tag|remote\s+-v|config\s+(?:--get|--list|--get-all|list))\b/.test(low) ||
    /^git(?:\.exe)?\s+(?:add|commit)\b/.test(low)
  )
}

function isSafeDev(low: string): boolean {
  if (/^(?:python|python3|py)(?:\.exe)?\s+(?:-c|-)\b/.test(low)) return false
  if (/^node(?:\.exe)?\s+-e\b/.test(low) || /^php(?:\.exe)?\s+-r\b/.test(low)) return false
  if (/^(?:python|python3|py)(?:\.exe)?\s+/.test(low)) {
    return /\s-m\s+(?:pytest|unittest|json\.tool|compileall|py_compile)\b/.test(low) || /(?:^|\s)[\w./\\-]+\.py(?:\s|$)/.test(low)
  }
  if (/^node(?:\.exe)?\s+/.test(low)) return /\s--test\b|\s+[\w./\\-]+\.(?:m?js|cjs)(?:\s|$)/.test(low)
  if (/^php(?:\.exe)?\s+/.test(low)) {
    return /\s-l\b|\bartisan\s+test\b|\b(?:vendor[\\/]+bin[\\/]+phpunit|phpunit)\b|[\w./\\-]+\.php(?:\s|$)/.test(low)
  }
  if (/^composer(?:\.bat|\.phar)?\s+/.test(low)) return /^composer(?:\.bat|\.phar)?\s+(?:test|run-script|show)\b/.test(low)
  if (/^npm(?:\.cmd)?\s+/.test(low)) {
    return /^npm(?:\.cmd)?\s+(?:test|t|run\s+(?:build|test|lint|typecheck|check|dev|start|format)|ls|list|outdated)\b/.test(low)
  }
  if (/^npx(?:\.cmd)?\s+/.test(low)) return /^npx(?:\.cmd)?\s+(?:tsc|eslint|prettier|vite\s+build)\b/.test(low)
  if (/^(?:pytest|go|cargo|dotnet|make|vendor[\\/]+bin[\\/]+phpunit)\b/.test(low)) return true
  if (/^flutter(?:\.bat)?\s+(?:test|analyze|pub\s+get|--version)\b/.test(low)) return true
  if (/^dart(?:\.exe)?\s+(?:test|analyze|--version)\b/.test(low)) return true
  return false
}

function isSafeSegment(seg: string): boolean {
  const s = seg.trim()
  if (!s) return true
  const low = s.toLowerCase()
  // cualquier encadenado, redirección, subexpresión o sustitución queda para confirmar
  if (/[;&|><`]|\$\(/.test(s)) return false
  const first = low.split(/\s+/)[0]
  if (
    /^(?:cd|set-location|pwd|get-location|echo|write-output|ls|dir|gci|get-childitem|cat|type|gc|get-content|select-string|sls|findstr|where|which|get-command|gcm|get-item|gi|get-itemproperty|gp|test-path|resolve-path|get-date|get-filehash|get-process|gps|get-service|gsv|get-netipaddress|get-netipconfiguration|get-netadapter|ipconfig|whoami|hostname|ver|tree)$/.test(first)
  ) {
    return true
  }
  if (/^git(?:\.exe)?$/.test(first)) return isSafeGit(low)
  if (/^(?:python|python3|py|node|php|npm|npx|composer|pytest|go|cargo|dotnet|make|flutter|dart|vendor[\\/]+bin[\\/]+phpunit)(?:\.exe|\.cmd|\.bat|\.phar)?$/.test(first)) {
    return isSafeDev(low)
  }
  return false
}

function evalSegment(raw: string): Decision {
  const s = String(raw ?? "").trim()
  if (!s) return { effect: "allow", reason: "vacío" }
  for (const [re, why] of NEVER_RULES) if (re.test(s)) return { effect: "deny", reason: why }
  for (const [re, why] of ASK_RULES) if (re.test(s)) return { effect: "ask", reason: why }
  if (isSafeSegment(s)) return { effect: "allow", reason: "comando de lectura o pruebas habitual" }
  return { effect: "ask", reason: "comando no clasificado como seguro" }
}

function classifyShell(resources: string[]): Decision {
  let final: Decision = { effect: "allow", reason: "todos los comandos son de lectura/pruebas" }
  for (const r of resources) {
    const d = evalSegment(r)
    if (d.effect === "deny") return { effect: "deny", reason: `${d.reason}: ${String(r).slice(0, 120)}` }
    if (d.effect === "ask") final = { effect: "ask", reason: `${d.reason}: ${String(r).slice(0, 120)}` }
  }
  return final
}

// --------------------------------------------------------------------------- //
// Post-filtro de enlaces en la salida del asistente (solo agentes LINK_AGENTS)
// --------------------------------------------------------------------------- //
class UrlFilter {
  private buf = ""
  private inFence = false
  private policy: UrlPolicy

  constructor(policy: UrlPolicy) {
    this.policy = policy
  }

  private allowed(core: string): boolean {
    const norm = core.toLowerCase().replace(/\/+$/g, "")
    if (this.policy.urls.has(norm)) return true
    const h = hostOf(norm)
    if (h && this.policy.hosts.has(h)) return true
    return false
  }

  private repl(m: string): string {
    const trailMatch = m.match(/[.,;:!?»”"'`]+$/g)
    const trail = trailMatch ? trailMatch[0] : ""
    const core = trail ? m.slice(0, -trail.length) : m
    if (!core) return m
    if (this.allowed(core)) return m
    log(`enlace no verificado session=${this.policy.sessionID} url=${core.slice(0, 160)}`)
    return FLAG + trail
  }

  private filterText(seg: string): string {
    return seg.replace(newUrlRegex(), (m) => this.repl(m))
  }

  private filterLine(line: string): string {
    let out = ""
    let inCode = false
    for (const part of line.split(/(`)/)) {
      if (part === "`") {
        inCode = !inCode
        out += part
      } else {
        out += inCode ? part : this.filterText(part)
      }
    }
    return out
  }

  private process(text: string): string {
    let out = ""
    for (const piece of text.split(/(\n)/)) {
      if (piece === "\n") {
        out += "\n"
        continue
      }
      const trimmed = piece.trimStart()
      if (trimmed.startsWith("```")) {
        this.inFence = !this.inFence
        out += piece
      } else if (this.inFence) {
        out += piece
      } else {
        out += this.filterLine(piece)
      }
    }
    return out
  }

  feed(text: string): string {
    if (!text) return ""
    this.buf += text
    if (this.buf.length < 160) return ""
    let cut = this.buf.lastIndexOf("\n", this.buf.length - 160)
    let head: string
    if (cut !== -1) {
      head = this.buf.slice(0, cut + 1)
      this.buf = this.buf.slice(cut + 1)
    } else {
      if (this.buf.length < 420) return ""
      let end = this.buf.lastIndexOf(" ", this.buf.length - 160)
      if (end <= 0) end = this.buf.length - 160
      head = this.buf.slice(0, end + 1)
      this.buf = this.buf.slice(end + 1)
    }
    return this.process(head)
  }

  flush(): string {
    const head = this.buf
    this.buf = ""
    try {
      return this.process(head)
    } finally {
      this.inFence = false
    }
  }
}

function makeFilteredSse(resp: Response, policy: UrlPolicy): Response {
  const reader = resp.body!.getReader()
  const decoder = new TextDecoder()
  const encoder = new TextEncoder()
  const filter = new UrlFilter(policy)
  let lineBuf = ""
  let meta: any = null
  let closed = false

  function synthChunk(content: string): string {
    const chunk = {
      id: meta?.id ?? "chatcmpl-guardrails",
      object: "chat.completion.chunk",
      created: meta?.created ?? Math.floor(Date.now() / 1000),
      model: meta?.model ?? "",
      system_fingerprint: meta?.system_fingerprint ?? "fp_ollama",
      choices: [{ index: 0, delta: { content }, finish_reason: null }],
    }
    return "data: " + JSON.stringify(chunk)
  }

  function processLine(lineIn: string): string {
    const line = lineIn.endsWith("\r") ? lineIn.slice(0, -1) : lineIn
    const m = /^data:\s?(.*)$/.exec(line)
    if (!m) return line
    const payload = m[1].trim()
    if (payload === "[DONE]") {
      const tail = filter.flush()
      return (tail ? synthChunk(tail) + "\n\n" : "") + line
    }
    try {
      const obj = JSON.parse(payload)
      if (!meta) meta = obj
      let finish = false
      for (const ch of obj.choices ?? []) {
        if (ch && ch.delta && typeof ch.delta.content === "string") {
          ch.delta.content = filter.feed(ch.delta.content)
        }
        if (ch && ch.finish_reason !== undefined && ch.finish_reason !== null) finish = true
      }
      if (finish) {
        const tail = filter.flush()
        const pre = tail ? synthChunk(tail) + "\n\n" : ""
        return pre + "data: " + JSON.stringify(obj)
      }
      return "data: " + JSON.stringify(obj)
    } catch {
      return line
    }
  }

  function drain(final: boolean): string {
    let out = ""
    let idx: number
    while ((idx = lineBuf.indexOf("\n")) !== -1) {
      const line = lineBuf.slice(0, idx)
      lineBuf = lineBuf.slice(idx + 1)
      out += processLine(line) + "\n"
    }
    if (final && lineBuf.length) {
      out += processLine(lineBuf) + "\n"
      lineBuf = ""
    }
    return out
  }

  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        while (true) {
          if (closed) return
          const { done, value } = await reader.read()
          if (closed) return
          if (done) {
            lineBuf += decoder.decode()
            let out = drain(true)
            const tail = filter.flush()
            if (tail) out += synthChunk(tail) + "\n\n"
            if (out) controller.enqueue(encoder.encode(out))
            closed = true
            controller.close()
            return
          }
          lineBuf += decoder.decode(value, { stream: true })
          const out = drain(false)
          if (out) {
            controller.enqueue(encoder.encode(out))
            return
          }
        }
      } catch (e) {
        if (!closed) {
          closed = true
          log("link filter stream error session=" + policy.sessionID + ": " + String(e))
          try {
            controller.error(e)
          } catch {}
        }
      }
    },
    cancel(reason) {
      closed = true
      try {
        return reader.cancel(reason)
      } catch {
        return undefined
      }
    },
  })
  const headers = new Headers(resp.headers)
  headers.delete("content-length")
  headers.delete("content-encoding")
  return new Response(stream, { status: resp.status, statusText: resp.statusText, headers })
}

export default Plugin.define({
  id: "ia-guardrails",
  async setup(ctx: any) {
    log("plugin ia-guardrails cargado en " + String(ctx.location?.directory ?? "?"))

    // 1) Guardrails de comandos shell (principalmente agente local)
    try {
      await ctx.permission.hook("evaluate", (event: any) => {
        try {
          if (!["local", "personal"].includes(String(event.agent))) return
          if (event.action !== "shell") return
          if (event.effect === "deny") return // un deny configurado es final
          const resources: string[] = Array.isArray(event.resources)
            ? event.resources.map((x: any) => String(x))
            : [String(event.resources ?? "")]
          const dec = classifyShell(resources)
          event.effect = dec.effect
          if (dec.effect !== "allow") event.message = "Guardrails IA-Local: " + dec.reason
          if (dec.effect !== "allow") {
            log(`shell agent=${event.agent} effect=${dec.effect} cmd=${JSON.stringify(resources).slice(0, 300)} :: ${dec.reason}`)
          }
        } catch (e) {
          log("permission.evaluate error: " + String(e))
        }
      })
    } catch (e) {
      log("no se pudo registrar permission.evaluate: " + String(e))
    }

    // 1b) Adelgazar herramientas del agente personal: solo MCP ia-local_* (menos tokens y menos ruido)
    let loggedTools = false
    let loggedToolsAfter = false
    try {
      await ctx.session.hook("context", (event: any) => {
        try {
          if (event.agent !== "personal" || !event.tools || typeof event.tools !== "object") return
          const before = Object.keys(event.tools)
          if (!loggedTools) {
            loggedTools = true
            log("personal tools antes=" + before.length + " [" + before.join(",") + "]")
          }
          for (const name of Object.keys(event.tools)) {
            if (!name.startsWith("ia-local_")) delete event.tools[name]
          }
          if (!loggedToolsAfter) {
            loggedToolsAfter = true
            const after = Object.keys(event.tools)
            log("personal tools despues=" + after.length + " [" + after.join(",") + "]")
          }
        } catch (e) {
          log("context tools prune error: " + String(e))
        }
      })
    } catch (e) {
      log("no se pudo registrar context tools prune: " + String(e))
    }

    // 2) Refuerzo de la regla de enlaces en el prompt del sistema
    try {
      await ctx.session.hook("context", (event: any) => {
        try {
          if (event.agent !== "personal") return
          if (!event.system || !Array.isArray(event.system)) return
          event.system.push({
            type: "text",
            text:
              "Enlaces (guardrails): no inventes URLs ni dominios. Puedes usar o repetir los que aparezcan en el mensaje del usuario o en resultados de herramientas; si no aparecen, indica cómo buscarlos. " +
              "Las URLs no verificadas se marcan como [enlace no verificado].",
          })
        } catch (e) {
          log("context hook error: " + String(e))
        }
      })
    } catch (e) {
      log("no se pudo registrar context hook: " + String(e))
    }

    // 3) Captura de URLs respaldadas por el prompt (mensajes + resultados de herramientas)
    const policies = new Map<string, UrlPolicy | null>()
    try {
      await ctx.session.hook("http.request", async (event: any) => {
        try {
          if (event.kind !== "primary" || !LINK_AGENTS.has(String(event.agent))) return
          const url = String(event.request?.url ?? "")
          if (!url.includes("/chat/completions")) return
          const body = await event.request.clone().text()
          policies.set(String(event.sessionID), buildUrlPolicy(body, String(event.sessionID)))
        } catch (e) {
          policies.set(String(event.sessionID), null)
          log("http.request policy error: " + String(e))
        }
      })
    } catch (e) {
      log("no se pudo registrar http.request: " + String(e))
    }

    // 4) Post-filtro de enlaces no verificados en la respuesta en streaming
    try {
      await ctx.session.hook("http.response", (event: any) => {
        try {
          if (event.kind !== "primary" || !LINK_AGENTS.has(String(event.agent))) return
          const r = event.response
          const ct = String(r?.headers?.get?.("content-type") ?? "")
          if (!r || !r.body || !ct.includes("text/event-stream")) return
          const sid = String(event.sessionID)
          if (!policies.has(sid)) return
          const policy = policies.get(sid) ?? null
          policies.delete(sid)
          if (!policy) return
          event.response = makeFilteredSse(r, policy)
        } catch (e) {
          log("http.response filter error: " + String(e))
        }
      })
    } catch (e) {
      log("no se pudo registrar http.response: " + String(e))
    }

    return () => log("plugin ia-guardrails descargado")
  },
})
