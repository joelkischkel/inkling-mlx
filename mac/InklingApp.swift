// Inkling.app: self-contained. The engine's Python files ship inside the app (Contents/Resources/engine); the first
// launch installs Python + packages and downloads/builds the model into ~/InklingData (bootstrap.sh), then the app
// starts the engine and shows how to connect a harness. Build with app/mac/build.sh.
import Combine
import SwiftUI
import WebKit

let engineDir = Bundle.main.resourceURL!.appendingPathComponent("engine")
let data = URL(fileURLWithPath: ProcessInfo.processInfo.environment["INKLING_DATA"] ?? NSHomeDirectory() + "/InklingData")
// for the engine and bootstrap.sh: same data folder (INKLING_DATA overrides it, e.g. to test a first run)
let childEnv = ProcessInfo.processInfo.environment.merging([
    "INKLING_DATA": data.path, "INKLING_HOME": data.appendingPathComponent("models").path,
    "PYTHONPYCACHEPREFIX": data.appendingPathComponent("pycache").path,  // not into the app bundle (breaks its signature)
]) { $1 }
let python = data.appendingPathComponent("venv-mlx/bin/python")
let logURL = data.appendingPathComponent("logs/inkling-serve.log")
let setupLogURL = data.appendingPathComponent("logs/setup.log")
let base = "http://127.0.0.1:8090"
// the model the window's picker chose ("inkling" or "minicpm5"; one at a time, each needs ~9 GB) -> its API id
var chosenModel: String { setting("model", "inkling") }
func apiModelID(_ model: String) -> String { model == "minicpm5" ? "minicpm5-15b-a2.5b" : "inkling-2-mini" }

enum EngineState { case stopped, loading, ready, settingUp, setupFailed }

func setting<T>(_ key: String, _ fallback: T) -> T { UserDefaults.standard.object(forKey: key) as? T ?? fallback }

func exists(_ path: String) -> Bool { FileManager.default.fileExists(atPath: data.appendingPathComponent(path).path) }

@MainActor final class Engine: ObservableObject {
    @Published var state = EngineState.stopped
    @Published var stats: [String: Any] = [:]
    @Published var readyCount = 0  // bumps when the engine becomes ready, so the web views reload
    private var process: Process?
    private var setupProcess: Process?

    init() {
        Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in Task { @MainActor in await self.poll() } }
        Task { @MainActor in await self.launched() }  // here, not in a view: the window may be closed at launch
    }

    // first launch: set up (then the engine starts); afterwards: start the engine unless it's already running
    private func launched() async {
        if !isSetUp { setup(); return }
        if setting("startOnLaunch", true) {
            await poll()
            if state == .stopped { start() }
        }
    }

    var inRAMBuilt: Bool { exists("models/Inkling-2-Mini-MLX-128E-e2-a4/config.json") }
    var miniCPMBuilt: Bool { exists("models/MiniCPM5-15B-A2.5B-4bit-dyn-h8/config.json") }
    var isSetUp: Bool {
        FileManager.default.fileExists(atPath: python.path)
            && (inRAMBuilt || exists("models/Inkling-2-Mini-MLX-3bit-offload/experts_packed/layout.json"))
    }

    func poll() async {
        if setupProcess?.isRunning == true { state = .settingUp; return }
        if state == .setupFailed { return }
        var new = EngineState.stopped
        if let h = await getJSON("/health") {  // /health answers before the model has loaded
            new = h["model_ready"] as? Bool == true ? .ready : .loading
        } else if process?.isRunning == true {
            new = .loading
        }
        if new == .ready && state != .ready { readyCount += 1 }
        state = new
        stats = new == .ready ? (await getJSON("/inkling/stats") ?? [:]) : [:]
    }

    private func launch(_ exe: URL, _ args: [String], log url: URL) -> Process? {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        guard let log = try? FileHandle(forWritingTo: url) else { return nil }
        log.seekToEndOfFile()
        log.write("\n[Inkling.app] \(Date()) \(exe.lastPathComponent) \(args.joined(separator: " "))\n".data(using: .utf8)!)
        let p = Process()
        p.executableURL = exe
        p.arguments = args
        p.environment = childEnv.merging(["PYTHONUNBUFFERED": "1"]) { $1 }
        p.standardOutput = log
        p.standardError = log
        do { try p.run(); return p } catch {
            log.write("[Inkling.app] could not start: \(error)\n".data(using: .utf8)!)
            return nil
        }
    }

    // first run: Python, packages, model download + build (bootstrap.sh; skips what's done), then start the engine.
    // MiniCPM5 picked later: `inkling setup --model minicpm5` (download + 8-bit head build), then start.
    func setup() {
        let p = isSetUp && chosenModel == "minicpm5"
            ? launch(python, [engineDir.appendingPathComponent("inkling.py").path, "setup", "--model", "minicpm5"], log: setupLogURL)
            : launch(engineDir.appendingPathComponent("bootstrap.sh"), [], log: setupLogURL)
        p?.terminationHandler = { p in
            Task { @MainActor in
                self.setupProcess = nil
                if p.terminationStatus == 0 { self.state = .stopped; self.start() }
                else { self.state = .setupFailed }
            }
        }
        setupProcess = p
        state = p == nil ? .setupFailed : .settingUp
    }

    func start() {  // settings as the window's controls stored them
        if chosenModel == "minicpm5" {  // always in RAM with its own 16 experts; Inkling's mode/experts don't apply
            if !miniCPMBuilt { setup(); return }
            process = launch(python, [engineDir.appendingPathComponent("inkling.py").path, "serve", "--model", "minicpm5"],
                             log: logURL)
            if process != nil { state = .loading }
            return
        }
        let streamed = setting("streamed", false), experts = setting("experts", 6), cacheGB = setting("cacheGB", 5.0)
        var args = [engineDir.appendingPathComponent("inkling.py").path, "serve", "--experts", String(experts)]
        if streamed || !inRAMBuilt { args += ["--streamed", "--cache-gb", String(cacheGB)] }
        process = launch(python, args, log: logURL)
        if process != nil { state = .loading }
    }

    // Same as `inkling stop`, also for an engine started from the terminal or by an older build of the app.
    func stop() {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        p.arguments = ["-f", "inkling.py serve"]
        try? p.run()
        p.waitUntilExit()
        process = nil
    }

    // `inkling check --json`: this Mac and the chosen settings vs the recommended setup
    @Published var checks: [[String: String]] = []
    func runCheck(streamed: Bool, experts: Int, model: String) {
        guard FileManager.default.fileExists(atPath: python.path) else { return }
        let args = [engineDir.appendingPathComponent("inkling.py").path, "check", "--json", "--experts", String(experts),
                    "--model", model] + (streamed ? ["--streamed"] : [])
        Task.detached {
            let p = Process(), out = Pipe()
            p.executableURL = python
            p.arguments = args
            p.environment = childEnv
            p.standardOutput = out
            p.standardError = FileHandle.nullDevice
            var result = [["name": "Setup check", "status": "fail", "detail": "could not run inkling check", "fix": ""]]
            if (try? p.run()) != nil {
                let d = out.fileHandleForReading.readDataToEndOfFile()
                p.waitUntilExit()
                if let r = try? JSONSerialization.jsonObject(with: d) as? [[String: String]] { result = r }
            }
            let final = result
            await MainActor.run { self.checks = final }
        }
    }

    private func getJSON(_ path: String) async -> [String: Any]? {
        var req = URLRequest(url: URL(string: base + path)!)
        req.timeoutInterval = 2
        guard let (d, _) = try? await URLSession.shared.data(for: req) else { return nil }
        return try? JSONSerialization.jsonObject(with: d) as? [String: Any]
    }
}

struct WebView: NSViewRepresentable {
    let path: String
    let reload: Int
    func makeNSView(context: Context) -> WKWebView { WKWebView() }
    func updateNSView(_ view: WKWebView, context: Context) {
        if context.coordinator.loaded != reload {
            context.coordinator.loaded = reload
            view.load(URLRequest(url: URL(string: base + path)!))
        }
    }
    func makeCoordinator() -> Coordinator { Coordinator() }
    final class Coordinator { var loaded = -1 }
}

func tail(_ url: URL, _ bytes: UInt64 = 65536) -> String {
    guard let h = try? FileHandle(forReadingFrom: url) else { return "No log yet." }
    defer { try? h.close() }
    let size = (try? h.seekToEnd()) ?? 0
    try? h.seek(toOffset: size > bytes ? size - bytes : 0)
    return String(decoding: h.readDataToEndOfFile(), as: UTF8.self)
}

struct LogView: View {
    var url = logURL
    @State private var text = ""
    let timer = Timer.publish(every: 1, on: .main, in: .common).autoconnect()
    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                Text(text).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(8)
                Color.clear.frame(height: 1).id("end")
            }
            .onReceive(timer) { _ in
                // download progress bars redraw with \r: show only the latest state of each line
                let new = tail(url).split(separator: "\n", omittingEmptySubsequences: false)
                    .map { $0.split(separator: "\r").last.map(String.init) ?? "" }.joined(separator: "\n")
                if new != text { text = new; proxy.scrollTo("end") }
            }
        }
    }
}

struct SetupView: View {
    @EnvironmentObject var engine: Engine
    let retry: () -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if engine.state == .setupFailed {
                Label("Setup stopped. The log below says why; fix it and try again (finished steps are kept).",
                      systemImage: "xmark.octagon.fill").foregroundStyle(.red)
                Button("Try again", action: retry)
            } else {
                HStack { ProgressView().controlSize(.small); Text("Setting up — first run only").font(.headline) }
                Text(engine.isSetUp && chosenModel == "minicpm5"
                     ? "Downloads MiniCPM5 (9.4 GB; needs ~11 GB free disk) into ~/InklingData and builds its 8-bit-head "
                       + "version. The engine starts on its own when it's done."
                     : "Installs Python and its packages and downloads the model (8.6 GB; needs ~10 GB free disk), "
                       + "all into ~/InklingData. The engine starts on its own when it's done.")
                    .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            LogView(url: setupLogURL).background(.background.secondary).clipShape(.rect(cornerRadius: 6))
        }.padding(14)
    }
}

struct ConnectView: View {
    @EnvironmentObject var engine: Engine
    @AppStorage("model") private var model = "inkling"
    private var modelID: String { apiModelID(model) }
    private var pi: String { """
    "inkling-local": {
      "baseUrl": "\(base)/v1", "api": "openai-completions", "apiKey": "local",
      "models": [{ "id": "\(modelID)", "name": "\(model == "minicpm5" ? "MiniCPM5-15B-A2.5B" : "Inkling-2-Mini") (local)", "reasoning": true, "input": ["text"],
                   "contextWindow": 65536, "maxTokens": 16384,
                   "compat": { "thinkingFormat": "chat-template", "chatTemplateKwargs": { "reasoning_effort": "low" },
                               "maxTokensField": "max_tokens", "supportsDeveloperRole": false } }]
    }
    """ }
    var body: some View {
        Form {
            Section {
                row("Base URL", "\(base)/v1")
                row("API key", "local")
                row("Model", modelID)
            } header: {
                Text(engine.state == .ready ? "Ready: point any OpenAI-compatible harness here"
                     : "Connection details (the engine answers once it shows Ready)")
            } footer: {
                Text("Any model name works; any non-empty key works. Thinking comes back as reasoning_content. "
                     + "Send one request at a time. Listens on this Mac only.").foregroundStyle(.secondary)
            }
            Section("Environment variables (OpenAI SDKs, most CLIs)") {
                snippet("export OPENAI_BASE_URL=\(base)/v1 OPENAI_API_KEY=local")
            }
            Section("pi: add to \"providers\" in ~/.pi/agent/models.json") { snippet(pi) }
        }.formStyle(.grouped)
    }
    private func row(_ name: String, _ value: String) -> some View {
        LabeledContent(name) {
            HStack { Text(value).monospaced().textSelection(.enabled); copy(value) }
        }
    }
    private func snippet(_ s: String) -> some View {
        HStack(alignment: .top) {
            Text(s).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            copy(s)
        }
    }
    private func copy(_ s: String) -> some View {
        Button { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(s, forType: .string) } label: {
            Image(systemName: "doc.on.doc")
        }.buttonStyle(.borderless).help("Copy")
    }
}

struct CheckView: View {
    @EnvironmentObject var engine: Engine
    let recheck: () -> Void
    var body: some View {
        List {
            ForEach(engine.checks, id: \.self) { c in
                HStack(alignment: .firstTextBaseline) {
                    Image(systemName: ["ok": "checkmark.circle.fill", "warn": "exclamationmark.triangle.fill"][c["status"]!]
                          ?? "xmark.octagon.fill")
                        .foregroundStyle(["ok": Color.green, "warn": .orange][c["status"]!] ?? .red)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(Text(c["name"]!).bold())  \(Text(c["detail"]!).foregroundStyle(.secondary))")
                        if c["status"] != "ok" && !(c["fix"] ?? "").isEmpty {
                            Text(c["fix"]!).font(.callout).textSelection(.enabled)
                        }
                    }
                }.padding(.vertical, 2)
            }
            Button("Check again", action: recheck).padding(.top, 6)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var engine: Engine
    @AppStorage("model") private var model = "inkling"
    @AppStorage("streamed") private var streamed = false
    @AppStorage("experts") private var experts = 6
    @AppStorage("cacheGB") private var cacheGB = 5.0
    @AppStorage("startOnLaunch") private var startOnLaunch = true
    @State private var tab = 0

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 14) {
                Circle().fill(color).frame(width: 10, height: 10)
                Text(status).monospacedDigit()
                Spacer()
                Group {
                    Picker("", selection: $model) {
                        Text("Inkling").tag("inkling")
                        Text("MiniCPM5").tag("minicpm5")
                    }.pickerStyle(.segmented).fixedSize()
                        .help(engine.miniCPMBuilt ? "Which model the engine runs (one at a time)"
                              : "MiniCPM5 downloads on first Start (9.4 GB)")
                    if model == "inkling" {
                        Picker("", selection: $streamed) {
                            Text("In RAM").tag(false).disabled(!engine.inRAMBuilt)
                            Text("Streamed").tag(true)
                        }.pickerStyle(.segmented).fixedSize()
                        Stepper("Experts \(experts)", value: $experts, in: 4...8)
                        if streamed { Stepper("Cache \(cacheGB, specifier: "%.0f") GB", value: $cacheGB, in: 1...8) }
                    }
                }.disabled(engine.state != .stopped)
                Toggle("Start on launch", isOn: $startOnLaunch).toggleStyle(.checkbox)
                Button(engine.state == .stopped ? "Start" : "Stop") {
                    engine.state == .stopped ? engine.start() : engine.stop()
                }.keyboardShortcut(.defaultAction)
                    .disabled(engine.state == .settingUp || engine.state == .setupFailed)
            }
            .padding(.horizontal, 12).padding(.vertical, 8)
            if !problems.isEmpty && tab != 4 && engine.isSetUp {
                Button { tab = 4 } label: {
                    Label("Differs from the recommended setup: " + problems.map { $0["name"]! }.joined(separator: ", "),
                          systemImage: "exclamationmark.triangle.fill")
                }.buttonStyle(.link).foregroundStyle(.orange).padding(.bottom, 6)
            }
            Divider()
            if engine.state == .settingUp || engine.state == .setupFailed {
                SetupView(retry: engine.setup)
            } else {
                ZStack {  // all tabs stay alive, so switching tabs keeps the chat
                    page(0, ConnectView())
                    page(1, WebView(path: "/", reload: engine.readyCount))
                    page(2, WebView(path: "/cockpit", reload: engine.readyCount))
                    page(3, LogView())
                    page(4, CheckView(recheck: recheck))
                    if engine.state != .ready && (tab == 1 || tab == 2) {
                        Text(engine.state == .loading ? "Loading the model…" : "Engine stopped.")
                            .font(.title3).foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, maxHeight: .infinity).background(.background)
                    }
                }
            }
        }
        .toolbar {
            Picker("", selection: $tab) {
                Text("Connect").tag(0); Text("Chat").tag(1); Text("Cockpit").tag(2); Text("Log").tag(3); Text("Check").tag(4)
            }.pickerStyle(.segmented)
        }
        .onAppear(perform: recheck)
        .onChange(of: model) { recheck() }
        .onChange(of: streamed) { recheck() }
        .onChange(of: experts) { recheck() }
        .onChange(of: engine.state) { if engine.state == .stopped || engine.state == .ready { recheck() } }
        .frame(minWidth: 820, minHeight: 560)
    }

    private func recheck() { engine.runCheck(streamed: streamed, experts: experts, model: model) }
    private var problems: [[String: String]] { engine.checks.filter { $0["status"] != "ok" } }

    private func page(_ i: Int, _ v: some View) -> some View {
        v.opacity(tab == i ? 1 : 0).allowsHitTesting(tab == i)
    }

    private var color: Color {
        [.stopped: .gray, .loading: .orange, .ready: .green, .settingUp: .blue, .setupFailed: .red][engine.state]!
    }

    private var status: String {
        switch engine.state {
        case .stopped: return "Stopped"
        case .loading: return "Loading…"
        case .settingUp: return "Setting up…"
        case .setupFailed: return "Setup failed"
        case .ready:
            let name = (engine.stats["model"] as? String ?? "").contains("MiniCPM5") ? "MiniCPM5" : "Inkling"
            let mode = name + " · " + (engine.stats["in_ram"] as? Bool == true ? "in RAM" : "streamed")
            let mem = engine.stats["active_memory_gb"] as? Double ?? 0
            return "Ready · \(mode) · \(String(format: "%.1f", mem)) GB · API \(base)/v1"
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var engine: Engine?
    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { false }
    func applicationShouldTerminate(_ app: NSApplication) -> NSApplication.TerminateReply {
        guard let engine, engine.state == .loading || engine.state == .ready else { return .terminateNow }
        let alert = NSAlert()
        alert.messageText = "Stop the engine too?"
        alert.informativeText = "It keeps ~10 GB of memory in use while it runs. Connected harnesses need it running."
        alert.addButton(withTitle: "Stop Engine")
        alert.addButton(withTitle: "Keep Running")
        alert.addButton(withTitle: "Cancel")
        switch alert.runModal() {
        case .alertFirstButtonReturn: MainActor.assumeIsolated { engine.stop() }; return .terminateNow
        case .alertSecondButtonReturn: return .terminateNow
        default: return .terminateCancel
        }
    }
}

@main struct InklingApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var engine = Engine()
    var body: some Scene {
        Window("Inkling", id: "main") {
            ContentView().environmentObject(engine).onAppear { delegate.engine = engine }
        }
        MenuBarExtra("Inkling", systemImage: "square.grid.3x3.fill") {
            Text(engine.state == .ready ? "Engine ready · \(base)/v1" : engine.state == .loading ? "Engine loading…"
                 : engine.state == .settingUp ? "Setting up…" : "Engine stopped")
            if engine.state == .ready || engine.state == .loading { Button("Stop Engine") { engine.stop() } }
            Button("Open Window") { NSApp.activate(); NSApp.windows.first?.makeKeyAndOrderFront(nil) }
            Divider()
            Button("Quit") { NSApp.terminate(nil) }
        }
    }
}
