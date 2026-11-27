import SwiftUI
import AppKit
import UniformTypeIdentifiers

enum CompressMode: String, CaseIterable, Identifiable {
    case fast, auto, smallest
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
}

enum WorkState: Equatable {
    case idle, working
    case done(inputBytes: UInt64, outputBytes: UInt64, outputURL: URL)
    case failed(String)
}

enum PiprError: LocalizedError {
    case failed(String)
    var errorDescription: String? {
        guard case .failed(let message) = self else { return nil }
        let text = message.trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? "Couldn’t complete." : text
    }
}

final class Runner {
    static let shared = Runner()
    private var task: Process?
    private let taskLock = NSLock()
    private let workQueue = DispatchQueue(label: "pipr.runner.serial")

    private final class PipeCapture {
        private let handle: FileHandle
        private let lock = NSLock()
        private var data = Data()

        init(pipe: Pipe) { handle = pipe.fileHandleForReading }

        func start() {
            handle.readabilityHandler = { [weak self] fileHandle in
                self?.append(fileHandle.availableData)
            }
        }

        func finish() -> Data {
            handle.readabilityHandler = nil
            append(handle.readDataToEndOfFile())
            lock.lock()
            defer { lock.unlock() }
            return data
        }

        private func append(_ chunk: Data) {
            guard !chunk.isEmpty else { return }
            lock.lock()
            data.append(chunk)
            lock.unlock()
        }
    }

    func cancel() {
        taskLock.lock(); let current = task; taskLock.unlock()
        current?.terminate()
    }

    private func executable() throws -> URL {
        if let url = Bundle.main.resourceURL?.appendingPathComponent("pipr"), FileManager.default.fileExists(atPath: url.path) { return url }
        throw PiprError.failed("Compressor missing.")
    }

    private func unique(_ url: URL) -> URL {
        guard FileManager.default.fileExists(atPath: url.path) else { return url }
        let dir = url.deletingLastPathComponent(), base = url.deletingPathExtension().lastPathComponent, ext = url.pathExtension
        for i in 2...999 {
            let candidate = dir.appendingPathComponent(ext.isEmpty ? "\(base) \(i)" : "\(base) \(i).\(ext)")
            if !FileManager.default.fileExists(atPath: candidate.path) { return candidate }
        }
        return url
    }

    private func run(_ arguments: [String]) throws -> String {
        let process = Process(), outputPipe = Pipe(), errorPipe = Pipe()
        process.executableURL = try executable()
        process.arguments = arguments
        process.standardOutput = outputPipe
        process.standardError = errorPipe
        let output = PipeCapture(pipe: outputPipe), errorOutput = PipeCapture(pipe: errorPipe)
        output.start(); errorOutput.start()
        taskLock.lock(); task = process; taskLock.unlock()
        do {
            try process.run()
        } catch {
            taskLock.lock(); task = nil; taskLock.unlock()
            _ = output.finish(); _ = errorOutput.finish()
            throw error
        }
        process.waitUntilExit()
        taskLock.lock(); task = nil; taskLock.unlock()
        let stdoutData = output.finish(), stderrData = errorOutput.finish()
        if process.terminationStatus != 0 {
            throw PiprError.failed(String(data: stderrData, encoding: .utf8) ?? "Couldn’t complete.")
        }
        return String(data: stdoutData, encoding: .utf8) ?? ""
    }

    private func jsonResult(_ text: String) throws -> (outputs: [URL], inputBytes: UInt64, outputBytes: UInt64) {
        guard let line = text.split(whereSeparator: \.isNewline).first,
              let data = line.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let outputStrings = object["outputs"] as? [String] else {
            throw PiprError.failed("Compressor returned an invalid result.")
        }
        func number(_ key: String) -> UInt64 {
            if let n = object[key] as? NSNumber { return n.uint64Value }
            return 0
        }
        return (outputStrings.map { URL(fileURLWithPath: $0) }, number("inputBytes"), number("outputBytes"))
    }

    func process(_ input: [URL], mode: CompressMode) throws -> WorkState {
        try workQueue.sync { try processLocked(input, mode: mode) }
    }

    private func processLocked(_ input: [URL], mode: CompressMode) throws -> WorkState {
        let urls = input.filter(\.isFileURL), fm = FileManager.default
        guard let first = urls.first else { throw PiprError.failed("Couldn’t complete.") }
        if urls.allSatisfy({ ["pipr", "zip"].contains($0.pathExtension.lowercased()) }) {
            var inputBytes: UInt64 = 0, outputBytes: UInt64 = 0, firstOutput = first.deletingPathExtension()
            for archive in urls {
                let result = try jsonResult(run(["d", "-q", "--json", "--unique", archive.path]))
                guard result.outputs.count == 1, let out = result.outputs.first, fm.fileExists(atPath: out.path) else {
                    throw PiprError.failed("Couldn’t complete.")
                }
                inputBytes += result.inputBytes; outputBytes += result.outputBytes
                if archive == first { firstOutput = out }
            }
            return .done(inputBytes: inputBytes, outputBytes: outputBytes, outputURL: firstOutput)
        }
        let base = urls.count == 1 ? first.lastPathComponent : "Archive"
        let out = unique(first.deletingLastPathComponent().appendingPathComponent(base + ".pipr"))
        let result = try jsonResult(run(["c", "-q", "--json", "--mode", mode.rawValue, "-o", out.path] + urls.map(\.path)))
        guard result.outputs.contains(out), fm.fileExists(atPath: out.path) else { throw PiprError.failed("Couldn’t complete.") }
        return .done(inputBytes: result.inputBytes, outputBytes: result.outputBytes, outputURL: out)
    }
}

struct WindowConfigurator: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        let view = NSView(frame: .zero)
        DispatchQueue.main.async { configure(view.window) }
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        DispatchQueue.main.async { configure(view.window) }
    }

    private func configure(_ window: NSWindow?) {
        guard let window else { return }
        window.isOpaque = false
        window.backgroundColor = .clear
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.styleMask.insert(.fullSizeContentView)
        window.styleMask.remove(.titled)
        window.isMovableByWindowBackground = true
        window.hasShadow = false
        let desired = NSSize(width: 420, height: 320)
        if abs(window.frame.width - desired.width) > 0.5 || abs(window.frame.height - desired.height) > 0.5 {
            var frame = window.frame
            frame.origin.y += frame.height - desired.height
            frame.size = desired
            window.setFrame(frame, display: true)
        }
        [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton].forEach { window.standardWindowButton($0)?.isHidden = true }
    }
}

struct ModeSelector: View {
    @Binding var mode: CompressMode
    @State private var dragPosition: CGFloat?
    @FocusState private var focused: Bool

    private func position(for mode: CompressMode) -> CGFloat { CGFloat(CompressMode.allCases.firstIndex(of: mode) ?? 1) }
    private func mode(at index: Int) -> CompressMode { CompressMode.allCases[index] }

    var body: some View {
        GeometryReader { geometry in
            let segment = geometry.size.width / 3
            let position = dragPosition ?? position(for: mode)
            let active = Int((position + 0.5).rounded(.down))
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(Color.primary.opacity(0.06))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Color.primary.opacity(0.12), lineWidth: 1))
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color.primary.opacity(0.16))
                    .frame(width: segment - 4, height: geometry.size.height - 4)
                    .offset(x: 2 + position * segment)
                HStack(spacing: 0) {
                    ForEach(Array(CompressMode.allCases.enumerated()), id: \.element.id) { index, item in
                        Text(item.title)
                            .font(.system(size: 13, weight: active == index ? .semibold : .regular))
                            .frame(width: segment)
                    }
                }
            }
            .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in dragPosition = min(2, max(0, value.location.x / segment - 0.5)) }
                    .onEnded { value in
                        let selected = min(2, max(0, Int((value.location.x / segment).rounded(.down))))
                        withAnimation(.spring(response: 0.34, dampingFraction: 0.52)) {
                            mode = mode(at: selected)
                            dragPosition = nil
                        }
                    }
            )
        }
        .frame(width: 250, height: 29)
        .focusable(true)
        .focused($focused)
        .onMoveCommand { direction in
            let current = Int(position(for: mode))
            if direction == .right { mode = mode(at: min(2, current + 1)) }
            if direction == .left { mode = mode(at: max(0, current - 1)) }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Compression speed")
        .accessibilityValue(mode.title)
        .accessibilityAdjustableAction { direction in
            let current = Int(position(for: mode))
            if direction == .increment { mode = mode(at: min(2, current + 1)) }
            if direction == .decrement { mode = mode(at: max(0, current - 1)) }
        }
    }
}

struct ContentView: View {
    @State private var mode: CompressMode = .auto
    @State private var state: WorkState = .idle
    @State private var targeted = false
    @State private var cancelRequested = false
    @State private var queued: [[URL]] = []
    @State private var chromeVisible = false
    @State private var chromeHot = false

    private func bytes(_ n: UInt64) -> String { ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .file) }
    private func savings(_ input: UInt64, _ output: UInt64) -> String {
        guard input > 0, output < input else { return "" }
        return " · −" + String(Int((Double(input - output) / Double(input) * 100).rounded())) + "%"
    }
    private func cancelWork() { cancelRequested = true; queued.removeAll(); Runner.shared.cancel() }

    private func handle(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        if state == .working { queued.append(urls); return }
        cancelRequested = false
        state = .working
        let selected = mode
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let result = try Runner.shared.process(urls, mode: selected)
                DispatchQueue.main.async { finish(with: result) }
            } catch {
                DispatchQueue.main.async { finish(with: .failed(error.localizedDescription)) }
            }
        }
    }

    private func announce(_ message: String) {
        NSAccessibility.post(element: NSApp as Any, notification: .announcementRequested, userInfo: [.announcement: message])
    }

    private func finish(with result: WorkState) {
        withAnimation(.spring(response: 0.35, dampingFraction: 0.75)) {
            state = cancelRequested ? .idle : result
        }
        if cancelRequested { queued.removeAll(); return }
        switch result {
        case .done: announce("Complete")
        case .failed(let message): announce("Error. \(message)")
        default: break
        }
        if !queued.isEmpty { handle(queued.removeFirst()) }
    }

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .fill(.ultraThinMaterial)
                .overlay(RoundedRectangle(cornerRadius: 28, style: .continuous).strokeBorder(targeted ? Color.accentColor : Color.white.opacity(0.16), lineWidth: targeted ? 2 : 1))
                .shadow(color: .black.opacity(targeted ? 0.18 : 0.08), radius: targeted ? 18 : 10, y: 4)

            VStack(spacing: 16) {
                Group {
                    switch state {
                    case .idle:
                        Button(action: chooseFiles) {
                            Image(systemName: "arrow.down.doc.fill")
                                .font(.system(size: 72, weight: .light))
                                .symbolRenderingMode(.hierarchical)
                                .frame(width: 112, height: 112)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .keyboardShortcut("o", modifiers: .command)
                        .accessibilityLabel("Choose files")
                    case .working:
                        VStack(spacing: 10) {
                            ProgressView().controlSize(.large).scaleEffect(1.25)
                            Button(action: cancelWork) {
                                Image(systemName: "xmark.circle.fill").font(.title2).foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .keyboardShortcut(.cancelAction)
                            .accessibilityLabel("Cancel")
                        }
                    case .done(let inputBytes, let outputBytes, let outputURL):
                        VStack(spacing: 12) {
                            Image(systemName: "checkmark").font(.system(size: 54, weight: .light)).foregroundStyle(.green)
                            HStack(spacing: 8) {
                                Text(bytes(inputBytes)); Image(systemName: "arrow.right"); Text(bytes(outputBytes)).fontWeight(.semibold)
                            }
                            .font(.title3)
                            Button(action: { NSWorkspace.shared.activateFileViewerSelecting([outputURL]) }) {
                                Text(outputURL.lastPathComponent + savings(inputBytes, outputBytes))
                                    .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).frame(maxWidth: 290)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Show output in Finder")
                        }
                        .draggable(outputURL)
                    case .failed(let message):
                        VStack(spacing: 8) {
                            Image(systemName: "exclamationmark").font(.system(size: 52, weight: .light)).foregroundStyle(.red)
                            Text(message).font(.caption).foregroundStyle(.secondary).lineLimit(2).multilineTextAlignment(.center).frame(maxWidth: 290)
                        }
                    }
                }
                .frame(height: 112)

                ModeSelector(mode: $mode)
                    .opacity(state == .working ? 0.45 : 1)
                    .allowsHitTesting(state != .working)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(28)

            HStack(spacing: 9) {
                windowButton("xmark") { hostWindow()?.close() }
                windowButton("minus") { hostWindow()?.miniaturize(nil) }
                windowButton("plus") { hostWindow()?.zoom(nil) }
            }
            .padding(.leading, 9)
            .padding(.top, 12)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .opacity(chromeVisible ? 1 : 0)
            .offset(y: chromeVisible ? 0 : -12)
            .allowsHitTesting(chromeVisible)
        }
        .animation(.easeOut(duration: 0.15), value: chromeVisible)
        .padding(2)
        .frame(width: 420, height: 320)
        .ignoresSafeArea(.all, edges: .top)
        .background(WindowConfigurator().allowsHitTesting(false))
        .accessibilityLabel("Compression drop area")
        .onContinuousHover(coordinateSpace: .local) { phase in
            switch phase {
            case .active(let location):
                chromeVisible = location.x < 112 && location.y < 32
                chromeHot = location.x < 74 && location.y < 28
            case .ended:
                chromeVisible = false
                chromeHot = false
            }
        }
        .onDrop(of: [UTType.fileURL], isTargeted: $targeted) { providers in
            loadURLs(providers) { handle($0) }
            return true
        }
        .onOpenURL { handle([$0]) }
        .onExitCommand { if state == .working { cancelWork() } }
        .onTapGesture {
            if case .done = state { state = .idle }
            if case .failed = state { state = .idle }
        }
    }

    private func hostWindow() -> NSWindow? { NSApp.keyWindow ?? NSApp.windows.first }

    private func windowButton(_ symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            ZStack {
                Circle().fill(Color(white: 0.58))
                if chromeHot { Image(systemName: symbol).font(.system(size: 8, weight: .black)).foregroundStyle(.black.opacity(0.58)) }
            }
            .frame(width: 14, height: 14)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(symbol == "xmark" ? "Close" : symbol == "minus" ? "Minimize" : "Zoom")
    }

    private func chooseFiles() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.canCreateDirectories = false
        panel.begin { if $0 == .OK { handle(panel.urls) } }
    }

    private func loadURLs(_ providers: [NSItemProvider], completion: @escaping ([URL]) -> Void) {
        let group = DispatchGroup(), lock = NSLock()
        var urls = [URL?](repeating: nil, count: providers.count)
        for (index, provider) in providers.enumerated() {
            group.enter()
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                defer { group.leave() }
                let url = (item as? URL) ?? (item as? Data).flatMap { URL(dataRepresentation: $0, relativeTo: nil) }
                lock.lock(); urls[index] = url; lock.unlock()
            }
        }
        group.notify(queue: .main) { completion(urls.compactMap { $0 }) }
    }
}

@main
struct PiprApp: App {
    var body: some Scene {
        Window("pipr", id: "main") { ContentView() }
            .windowStyle(.hiddenTitleBar)
            .windowResizability(.contentSize)
    }
}
