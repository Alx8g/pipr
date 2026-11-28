import SwiftUI
import AppKit
import UniformTypeIdentifiers
import Security
import Darwin

enum CompressMode: String, CaseIterable, Identifiable {
    case fast, auto, smallest
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
}

enum ArchiveFormat: String, CaseIterable, Identifiable {
    case pipr, zip
    var id: String { rawValue }
    var title: String { self == .pipr ? "pipr · smaller" : "zip · compatible" }
    var ext: String { rawValue }
}

enum WorkState: Equatable {
    case idle, working
    case done(inputBytes: UInt64, outputBytes: UInt64, outputURL: URL)
    case failed(String)
}

enum WorkProgress: Equatable {
    case indeterminate
    case determinate(done: UInt64, total: UInt64)

    var percent: Int? {
        guard case .determinate(let done, let total) = self, total > 0 else { return nil }
        let fraction = min(1, Double(done) / Double(total))
        return max(0, min(100, Int((fraction * 100).rounded(.down))))
    }

    var fraction: Double {
        guard case .determinate(let done, let total) = self, total > 0 else { return 0 }
        return max(0, min(1, Double(done) / Double(total)))
    }
}

struct ProgressEvent {
    enum Kind {
        case jobStart, stageStart, progress, stageEnd, jobEnd, error
    }

    let kind: Kind
    let stage: String?
    let doneBytes: UInt64?
    let totalBytes: UInt64?
    let message: String?

    init?(object: [String: Any]) {
        guard let rawKind = (object["event"] as? String) ?? (object["type"] as? String) else { return nil }
        let normalized = rawKind.lowercased().replacingOccurrences(of: "_", with: "-")
        switch normalized {
        case "job-start", "jobstart": kind = .jobStart
        case "stage-start", "stagestart": kind = .stageStart
        case "progress": kind = .progress
        case "stage-end", "stageend": kind = .stageEnd
        case "job-end", "jobend", "complete", "completed": kind = .jobEnd
        case "error", "job-error": kind = .error
        default: return nil
        }
        stage = object["stage"] as? String
        doneBytes = Self.bytes(object["doneBytes"])
        totalBytes = Self.bytes(object["totalBytes"])
        message = object["message"] as? String
    }

    private static func bytes(_ value: Any?) -> UInt64? {
        if let number = value as? NSNumber {
            guard !(value is Bool) else { return nil }
            switch String(cString: number.objCType) {
            case "Q", "L", "I", "S", "C":
                return number.uint64Value
            case "q", "l", "i", "s", "c":
                let signed = number.int64Value
                return signed >= 0 ? UInt64(signed) : nil
            default:
                return UInt64(exactly: number.doubleValue)
            }
        }
        if let string = value as? String { return UInt64(string.trimmingCharacters(in: .whitespacesAndNewlines)) }
        return nil
    }
}

// The CLI's byte counters are exact for their named stage, but stages are not
// weighted against one another.  Reset at boundaries rather than synthesizing
// an overall percentage that the event stream does not actually know.
final class JobProgressTracker {
    private let lock = NSLock()
    private let sink: (WorkProgress) -> Void
    private var currentStage: String?
    private var lastDone: UInt64?
    private var total: UInt64?
    private var lastEmitted: WorkProgress = .indeterminate
    private var valid = true

    init(sink: @escaping (WorkProgress) -> Void) { self.sink = sink }

    func consume(_ event: ProgressEvent) {
        var emission: WorkProgress?
        lock.lock()
        switch event.kind {
        case .jobStart:
            resetStage()
            lastEmitted = .indeterminate
            emission = .indeterminate
        case .stageEnd, .jobEnd:
            resetStage()
            if lastEmitted != .indeterminate {
                lastEmitted = .indeterminate
                emission = .indeterminate
            }
        case .stageStart:
            resetStage()
            currentStage = event.stage
            total = event.totalBytes
            if lastEmitted != .indeterminate {
                lastEmitted = .indeterminate
                emission = .indeterminate
            }
        case .progress:
            if let stage = event.stage, stage != currentStage {
                resetStage()
                currentStage = stage
                if lastEmitted != .indeterminate {
                    lastEmitted = .indeterminate
                    emission = .indeterminate
                }
            }
            guard let done = event.doneBytes else { break }
            guard let eventTotal = event.totalBytes ?? total else {
                if lastEmitted != .indeterminate {
                    lastEmitted = .indeterminate
                    emission = .indeterminate
                }
                break
            }
            if valid {
                if eventTotal == 0 || done > eventTotal || done < (lastDone ?? 0) || (total != nil && total != eventTotal) {
                    valid = false
                    if lastEmitted != .indeterminate {
                        lastEmitted = .indeterminate
                        emission = .indeterminate
                    }
                } else {
                    total = total ?? eventTotal
                    lastDone = done
                    let next = WorkProgress.determinate(done: done, total: eventTotal)
                    if next != lastEmitted {
                        lastEmitted = next
                        emission = next
                    }
                }
            }
        case .error:
            break
        }
        lock.unlock()
        if let emission { sink(emission) }
    }

    private func resetStage() {
        currentStage = nil
        lastDone = nil
        total = nil
        valid = true
    }
}


enum PiprKeychain {
    private static let service = "com.pipr.archiver"

    static func password(for account: String) -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func save(_ password: String, account: String) {
        guard let data = password.data(using: .utf8) else { return }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account
        ]
        SecItemDelete(query as CFDictionary)
        var add = query
        add[kSecValueData as String] = data
        SecItemAdd(add as CFDictionary, nil)
    }
}

struct PasswordPromptResult {
    let password: String
    let remember: Bool
}

enum PasswordPrompt {
    static func prompt(title: String, confirm: Bool, window: NSWindow?, completion: @escaping (PasswordPromptResult?) -> Void) {
        let alert = NSAlert()
        alert.messageText = title
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")

        let first = NSSecureTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        first.placeholderString = "Password"
        let remember = NSButton(checkboxWithTitle: "Remember in Keychain", target: nil, action: nil)
        remember.state = .off

        let stack = NSStackView(frame: NSRect(x: 0, y: 0, width: 260, height: confirm ? 88 : 60))
        stack.orientation = .vertical
        stack.spacing = 8
        stack.addArrangedSubview(first)

        var second: NSSecureTextField?
        if confirm {
            let confirmation = NSSecureTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
            confirmation.placeholderString = "Confirm password"
            stack.addArrangedSubview(confirmation)
            second = confirmation
        }
        stack.addArrangedSubview(remember)
        alert.accessoryView = stack
        alert.window.initialFirstResponder = first

        let finish: (NSApplication.ModalResponse) -> Void = { response in
            guard response == .alertFirstButtonReturn, !first.stringValue.isEmpty else {
                completion(nil)
                return
            }
            if let second, first.stringValue != second.stringValue {
                completion(nil)
                return
            }
            completion(PasswordPromptResult(password: first.stringValue, remember: remember.state == .on))
        }

        if let window {
            alert.beginSheetModal(for: window, completionHandler: finish)
        } else {
            finish(alert.runModal())
        }
    }
}

enum PiprError: LocalizedError {
    case failed(String)
    case cancelled

    var errorDescription: String? {
        switch self {
        case .failed(let message):
            let text = message.trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty ? "Couldn’t complete." : text
        case .cancelled:
            return "Cancelled."
        }
    }
}

final class Runner {
    static let shared = Runner()
    private var task: Process?
    private var cancellationRequested = false
    private let taskLock = NSLock()
    private let workQueue = DispatchQueue(label: "pipr.runner.serial")

    private class PipeCapture {
        private let handle: FileHandle
        private let finished = DispatchSemaphore(value: 0)
        private var data = Data()

        init(pipe: Pipe) { handle = pipe.fileHandleForReading }

        func start() {
            DispatchQueue.global(qos: .userInitiated).async { self.readLoop() }
        }

        private func readLoop() {
            defer { finished.signal() }
            while true {
                // availableData returns as soon as any pipe bytes arrive, which keeps
                // progress events live while stdout and stderr are drained concurrently.
                let chunk = handle.availableData
                guard !chunk.isEmpty else {
                    finishReading()
                    return
                }
                consume(chunk)
            }
        }

        func consume(_ chunk: Data) { data.append(chunk) }
        func finishReading() {}

        func finish() -> Data {
            finished.wait()
            return data
        }
    }

    private final class EventPipeCapture: PipeCapture {
        private var pending = Data()
        private var diagnosticData = Data()
        private let onEvent: (ProgressEvent) -> Void

        init(pipe: Pipe, onEvent: @escaping (ProgressEvent) -> Void) {
            self.onEvent = onEvent
            super.init(pipe: pipe)
        }

        override func consume(_ chunk: Data) {
            pending.append(chunk)
            while let newline = pending.firstIndex(of: 0x0a) {
                let line = pending.subdata(in: pending.startIndex..<newline)
                pending.removeSubrange(pending.startIndex...newline)
                processLine(line)
            }
        }

        override func finishReading() {
            guard !pending.isEmpty else { return }
            processLine(pending)
            pending.removeAll()
        }

        func finishDiagnostics() -> Data {
            _ = finish()
            return diagnosticData
        }

        private func processLine(_ rawLine: Data) {
            var line = rawLine
            if line.last == 0x0d { line.removeLast() }
            guard line.contains(where: { $0 != 0x20 && $0 != 0x09 }) else { return }
            if let object = try? JSONSerialization.jsonObject(with: line, options: [.fragmentsAllowed]) {
                if let dictionary = object as? [String: Any], let event = ProgressEvent(object: dictionary) {
                    if event.kind == .error, let message = event.message, !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        appendDiagnostic(Data((message + "\n").utf8))
                    } else {
                        onEvent(event)
                    }
                }
                return
            }
            appendDiagnostic(line)
        }

        private func appendDiagnostic(_ line: Data) {
            diagnosticData.append(line)
            diagnosticData.append(0x0a)
        }
    }

    func beginJob() {
        taskLock.lock()
        cancellationRequested = false
        taskLock.unlock()
    }

    func cancel() {
        taskLock.lock()
        cancellationRequested = true
        let current = task
        taskLock.unlock()
        if let current, current.isRunning { terminate(current) }
    }

    private func terminate(_ process: Process) {
        process.terminate()
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 1.25) { [weak self] in
            guard let self else { return }
            taskLock.lock()
            let stillCurrent = self.task === process
            taskLock.unlock()
            if stillCurrent && process.isRunning { kill(process.processIdentifier, SIGKILL) }
        }
    }

    private func cancellationWasRequested() -> Bool {
        taskLock.lock()
        defer { taskLock.unlock() }
        return cancellationRequested
    }

    private func closeWrites(_ pipes: [Pipe]) {
        for pipe in pipes { try? pipe.fileHandleForWriting.close() }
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

    private func run(_ arguments: [String], password: String? = nil, progress: @escaping (WorkProgress) -> Void) throws -> String {
        let process = Process(), outputPipe = Pipe(), errorPipe = Pipe(), inputPipe = Pipe()
        process.executableURL = try executable()
        process.arguments = arguments
        process.standardOutput = outputPipe
        process.standardError = errorPipe
        process.standardInput = inputPipe
        let tracker = JobProgressTracker(sink: progress)
        let output = PipeCapture(pipe: outputPipe)
        let errorOutput = EventPipeCapture(pipe: errorPipe) { tracker.consume($0) }
        output.start(); errorOutput.start()
        taskLock.lock(); task = process; taskLock.unlock()
        defer {
            taskLock.lock()
            if task === process { task = nil }
            taskLock.unlock()
        }
        do {
            try process.run()
            if let password, let data = (password + "\n").data(using: .utf8) {
                inputPipe.fileHandleForWriting.write(data)
            }
            inputPipe.fileHandleForWriting.closeFile()
            closeWrites([outputPipe, errorPipe])
        } catch {
            closeWrites([outputPipe, errorPipe])
            _ = output.finish()
            _ = errorOutput.finishDiagnostics()
            throw error
        }
        if cancellationWasRequested() { terminate(process) }
        process.waitUntilExit()
        let stdoutData = output.finish()
        let stderrData = errorOutput.finishDiagnostics()
        if cancellationWasRequested() { throw PiprError.cancelled }
        if process.terminationStatus != 0 {
            throw PiprError.failed(String(decoding: stderrData, as: UTF8.self))
        }
        return String(decoding: stdoutData, as: UTF8.self)
    }

    private func jsonResult(_ text: String) throws -> (outputs: [URL], inputBytes: UInt64, outputBytes: UInt64) {
        guard let line = text.split(whereSeparator: \.isNewline).last,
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

    func process(_ input: [URL], mode: CompressMode, format: ArchiveFormat, operation: PiprIntegrationOperation? = nil, encrypt: Bool = false, password: String? = nil, progress: @escaping (WorkProgress) -> Void) throws -> WorkState {
        try workQueue.sync { try processLocked(input, mode: mode, format: format, operation: operation, encrypt: encrypt, password: password, progress: progress) }
    }

    private func processLocked(_ input: [URL], mode: CompressMode, format: ArchiveFormat, operation: PiprIntegrationOperation?, encrypt: Bool, password: String?, progress: @escaping (WorkProgress) -> Void) throws -> WorkState {
        let urls = input.filter(\.isFileURL), fm = FileManager.default
        guard let first = urls.first else { throw PiprError.failed("Couldn’t complete.") }
        if operation == .convertToZip {
            guard first.pathExtension.lowercased() == "pipr" else { throw PiprError.failed("Only pipr archives can be converted to ZIP.") }
            let out = unique(first.deletingPathExtension().appendingPathExtension("zip"))
            let arguments = ["tozip", "-q", "--json", "--events", first.path, out.path]
            let result = try jsonResult(run(arguments, progress: progress))
            guard result.outputs.contains(out), fm.fileExists(atPath: out.path) else { throw PiprError.failed("Couldn’t complete.") }
            return .done(inputBytes: result.inputBytes, outputBytes: result.outputBytes, outputURL: out)
        }
        let automaticExtraction = operation != .compress && urls.allSatisfy { ["pipr", "zip"].contains($0.pathExtension.lowercased()) }
        if operation == .extract || automaticExtraction {
            var inputBytes: UInt64 = 0, outputBytes: UInt64 = 0, firstOutput = first.deletingPathExtension()
            for archive in urls {
                var arguments = ["d", "-q", "--json", "--events", "--unique"]
                if password != nil { arguments.append("--password-stdin") }
                arguments.append(archive.path)
                let result = try jsonResult(run(arguments, password: password, progress: progress))
                guard result.outputs.count == 1, let out = result.outputs.first, fm.fileExists(atPath: out.path) else {
                    throw PiprError.failed("Couldn’t complete.")
                }
                inputBytes += result.inputBytes; outputBytes += result.outputBytes
                if archive == first { firstOutput = out }
            }
            return .done(inputBytes: inputBytes, outputBytes: outputBytes, outputURL: firstOutput)
        }
        let base = urls.count == 1 ? first.lastPathComponent : "Archive"
        let out = unique(first.deletingLastPathComponent().appendingPathComponent(base + "." + format.ext))
        let existedBefore = fm.fileExists(atPath: out.path)
        do {
            var arguments = ["c", "-q", "--json", "--events", "--mode", mode.rawValue]
            if encrypt {
                arguments.append("--encrypt")
                arguments.append("--password-stdin")
            }
            arguments += ["-o", out.path] + urls.map(\.path)
            let result = try jsonResult(run(arguments, password: password, progress: progress))
            guard result.outputs.contains(out), fm.fileExists(atPath: out.path) else { throw PiprError.failed("Couldn’t complete.") }
            return .done(inputBytes: result.inputBytes, outputBytes: result.outputBytes, outputURL: out)
        } catch {
            if !existedBefore, let piprError = error as? PiprError, case .cancelled = piprError { removePartialOutput(out) }
            throw error
        }
    }

    private func removePartialOutput(_ url: URL) {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory), !isDirectory.boolValue else { return }
        try? FileManager.default.removeItem(at: url)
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

struct FormatSelector: View {
    @Binding var format: ArchiveFormat

    var body: some View {
        HStack(spacing: 2) {
            ForEach(ArchiveFormat.allCases) { item in
                Text(item.title)
                    .font(.system(size: 10, weight: format == item ? .semibold : .regular))
                    .foregroundStyle(format == item ? .primary : .secondary)
                    .frame(width: item == .pipr ? 82 : 104, height: 20)
                    .background(Capsule().fill(Color.primary.opacity(format == item ? 0.15 : 0.0001)))
                    .contentShape(Capsule())
                    .onTapGesture {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.7)) { format = item }
                    }
            }
        }
        .padding(2)
        .background(Capsule().fill(Color.primary.opacity(0.055)))
        .overlay(Capsule().strokeBorder(Color.primary.opacity(0.11), lineWidth: 1))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Archive format")
        .accessibilityValue(format == .pipr ? "pipr, smaller" : "zip, larger")
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: format = .zip
            case .decrement: format = .pipr
            default: break
            }
        }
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

private struct IndeterminateRing: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var spinning = false
    @State private var pulsing = false

    var body: some View {
        Circle()
            .trim(from: 0, to: 0.28)
            .stroke(Color.primary.opacity(0.72), style: StrokeStyle(lineWidth: 3, lineCap: .round))
            .rotationEffect(.degrees(reduceMotion ? -90 : (spinning ? 270 : -90)))
            .opacity(reduceMotion ? (pulsing ? 0.42 : 0.78) : 1)
            .onAppear {
                spinning = false
                if reduceMotion {
                    withAnimation(.easeInOut(duration: 1.25).repeatForever(autoreverses: true)) { pulsing = true }
                } else {
                    withAnimation(.linear(duration: 0.85).repeatForever(autoreverses: false)) { spinning = true }
                }
            }
    }
}

private struct ProgressRing: View {
    let progress: WorkProgress

    var body: some View {
        VStack(spacing: 4) {
            ZStack {
                Circle().stroke(Color.primary.opacity(0.13), lineWidth: 3)
                if progress.percent == nil {
                    IndeterminateRing()
                        .transition(.opacity)
                } else {
                    Circle()
                        .trim(from: 0, to: progress.fraction)
                        .stroke(Color.primary.opacity(0.72), style: StrokeStyle(lineWidth: 3, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .transition(.opacity)
                }
            }
            .frame(width: 44, height: 44)
            Text(progress.percent.map { "\($0)%" } ?? " ")
                .font(.system(size: 11, weight: .medium).monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(height: 14)
        }
        .animation(.linear(duration: 0.12), value: progress)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Current stage progress")
        .accessibilityValue(progress.percent.map { "\($0) percent" } ?? "Indeterminate")
    }
}


struct ContentView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var mode: CompressMode = .auto
    @AppStorage("archiveFormat") private var format: ArchiveFormat = .pipr
    @State private var encrypt = false
    @State private var state: WorkState = .idle
    @State private var targeted = false
    @State private var cancelRequested = false
    @State private var progress: WorkProgress = .indeterminate
    @State private var activeJob: UUID?
    @State private var queued: [PiprWorkRequest] = []
    @State private var lastInputURLs: [URL] = []
    @State private var lastOperation: PiprIntegrationOperation?
    @State private var noteCopied = false
    @State private var chromeVisible = false
    @State private var chromeHot = false

    private var hasFinishedResult: Bool {
        if case .done = state { return true }
        return false
    }

    private var canConvertFinishedResult: Bool {
        guard case .done(_, _, let outputURL) = state, lastOperation == .compress else { return false }
        return outputURL.pathExtension.lowercased() == "pipr" && !encryptedArchive(outputURL)
    }

    private var controlsUnavailable: Bool {
        state == .working || (hasFinishedResult && !canConvertFinishedResult)
    }

    private var extractionInterface: Bool {
        lastOperation == .extract && state != .idle
    }

    private var stateAnimation: Animation {
        reduceMotion ? .easeInOut(duration: 0.14) : .spring(response: 0.34, dampingFraction: 0.86)
    }

    private var stateTransition: AnyTransition {
        guard !reduceMotion else { return .opacity }
        return .asymmetric(
            insertion: .opacity.combined(with: .scale(scale: 0.96)),
            removal: .opacity.combined(with: .scale(scale: 1.02))
        )
    }

    private func bytes(_ n: UInt64) -> String { ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .file) }
    private func savings(_ input: UInt64, _ output: UInt64) -> String {
        guard input > 0, output < input else { return "" }
        return " · −" + String(Int((Double(input - output) / Double(input) * 100).rounded())) + "%"
    }

    private func share(_ url: URL) {
        guard let window = hostWindow(), let view = window.contentView else { return }
        let mouse = NSEvent.mouseLocation
        let windowPoint = window.convertFromScreen(NSRect(origin: mouse, size: .zero)).origin
        let viewPoint = view.convert(windowPoint, from: nil)
        let anchor = NSRect(x: viewPoint.x - 1, y: viewPoint.y - 1, width: 2, height: 2)
        NSSharingServicePicker(items: [url]).show(relativeTo: anchor, of: view, preferredEdge: .minY)
    }

    private func copyRecipientNote(_ outputURL: URL) {
        var note = "Open this pipr archive in any browser with zero install (files stay on your device): https://alexafoot911-web.github.io/pipr/"
        if encryptedArchive(outputURL) {
            note += " It is password protected. Use the password I sent separately."
        }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(note, forType: .string)
        withAnimation(.easeInOut(duration: 0.14)) { noteCopied = true }
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.1) {
            withAnimation(.easeInOut(duration: 0.14)) { noteCopied = false }
        }
    }

    private func cancelWork() {
        guard state == .working, !cancelRequested else { return }
        cancelRequested = true
        queued.removeAll()
        progress = .indeterminate
        Runner.shared.cancel()
    }

    private func encryptedArchive(_ url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url), let data = try? handle.read(upToCount: 4) else { return false }
        try? handle.close()
        return data == Data([0x50, 0x50, 0x52, 0x58])
    }

    private func handle(_ urls: [URL], operation requestedOperation: PiprIntegrationOperation? = nil) {
        guard !urls.isEmpty else { return }
        let operation = requestedOperation ?? PiprArchiveClassifier.operationForAutomaticOpen(urls)
        let request = PiprWorkRequest(urls: urls, operation: operation, source: .programmatic)
        if state == .working { queued.append(request); return }

        let useEncryption = operation == .compress && encrypt && format == .pipr
        if useEncryption {
            DispatchQueue.main.async {
                PasswordPrompt.prompt(title: "Encrypt archive", confirm: true, window: hostWindow()) { prompt in
                    guard let prompt else { queued.removeAll(); return }
                    start(urls, operation: operation, encrypt: true, password: prompt.password,
                          compressionPasswordToSave: prompt.remember ? prompt.password : nil)
                }
            }
            return
        }

        if operation == .extract, let archive = urls.first(where: encryptedArchive) {
            let account = archive.path
            if let saved = PiprKeychain.password(for: account) {
                start(urls, operation: operation, encrypt: false, password: saved)
            } else {
                DispatchQueue.main.async {
                    PasswordPrompt.prompt(title: "Encrypted archive", confirm: false, window: hostWindow()) { prompt in
                        guard let prompt else { queued.removeAll(); return }
                        let credential = prompt.remember ? (account: account, password: prompt.password) : nil
                        start(urls, operation: operation, encrypt: false, password: prompt.password, credentialToSave: credential)
                    }
                }
            }
            return
        }

        start(urls, operation: operation, encrypt: false)
    }

    private func start(_ urls: [URL], operation: PiprIntegrationOperation, encrypt useEncryption: Bool,
                       password: String? = nil,
                       credentialToSave: (account: String, password: String)? = nil,
                       compressionPasswordToSave: String? = nil) {
        Runner.shared.beginJob()
        cancelRequested = false
        progress = .indeterminate
        let job = UUID()
        activeJob = job
        lastInputURLs = urls
        lastOperation = operation
        withAnimation(stateAnimation) {
            state = .working
        }
        let selected = mode
        let selectedFormat = format
        let progressLock = NSLock()
        var lastProgressTime: CFAbsoluteTime = 0
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let result = try Runner.shared.process(urls, mode: selected, format: selectedFormat, operation: operation, encrypt: useEncryption, password: password, progress: { update in
                    if update != .indeterminate {
                        let now = CFAbsoluteTimeGetCurrent()
                        progressLock.lock()
                        if now - lastProgressTime < 0.04 {
                            progressLock.unlock()
                            return
                        }
                        lastProgressTime = now
                        progressLock.unlock()
                    }
                    DispatchQueue.main.async {
                        guard activeJob == job, state == .working, !cancelRequested else { return }
                        progress = update
                    }
                })
                DispatchQueue.main.async { finish(with: result, job: job, credential: credentialToSave, compressionPassword: compressionPasswordToSave) }
            } catch {
                DispatchQueue.main.async { finish(with: .failed(error.localizedDescription), job: job, credential: nil) }
            }
        }
    }

    private func announce(_ message: String) {
        NSAccessibility.post(element: NSApp as Any, notification: .announcementRequested, userInfo: [.announcement: message])
    }

    private func finish(with result: WorkState, job: UUID, credential: (account: String, password: String)? = nil, compressionPassword: String? = nil) {
        guard activeJob == job else { return }
        activeJob = nil
        let wasCancelled = cancelRequested
        withAnimation(stateAnimation) {
            state = wasCancelled ? .idle : result
        }
        progress = .indeterminate
        if wasCancelled {
            cancelRequested = false
            queued.removeAll()
            return
        }
        if case .done(_, _, let outputURL) = result {
            if let credential { PiprKeychain.save(credential.password, account: credential.account) }
            if let compressionPassword { PiprKeychain.save(compressionPassword, account: outputURL.path) }
        }
        switch result {
        case .done: announce("Complete")
        case .failed(let message): announce("Error. \(message)")
        default: break
        }
        if case .failed = result {
            queued.removeAll()
            return
        }
        if !queued.isEmpty {
            let next = queued.removeFirst()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.38) {
                handle(next.urls, operation: next.operation)
            }
        }
    }

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .fill(.ultraThinMaterial)
                .overlay(RoundedRectangle(cornerRadius: 28, style: .continuous).strokeBorder(targeted ? Color.accentColor : Color.white.opacity(0.16), lineWidth: targeted ? 2 : 1))
                .shadow(color: .black.opacity(targeted ? 0.18 : 0.08), radius: targeted ? 18 : 10, y: 4)

            VStack(spacing: 16) {
                ZStack {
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
                        .transition(stateTransition)
                    case .working:
                        VStack(spacing: 8) {
                            ProgressRing(progress: progress)
                            Button(action: cancelWork) {
                                Image(systemName: "xmark.circle.fill").font(.title2).foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .keyboardShortcut(.cancelAction)
                            .disabled(cancelRequested)
                            .accessibilityLabel("Cancel")
                        }
                        .transition(stateTransition)
                    case .done(let inputBytes, let outputBytes, let outputURL):
                        VStack(spacing: 12) {
                            Image(systemName: "checkmark").font(.system(size: 54, weight: .light)).foregroundStyle(.green)
                            HStack(spacing: 8) {
                                Text(bytes(inputBytes)); Image(systemName: "arrow.right"); Text(bytes(outputBytes)).fontWeight(.semibold)
                            }
                            .font(.title3)
                            HStack(spacing: 10) {
                                Button(action: { NSWorkspace.shared.activateFileViewerSelecting([outputURL]) }) {
                                    Text(outputURL.lastPathComponent + savings(inputBytes, outputBytes))
                                        .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).frame(maxWidth: 220)
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel("Show output in Finder")

                                Button(action: { share(outputURL) }) {
                                    Image(systemName: "square.and.arrow.up")
                                        .font(.system(size: 11, weight: .medium))
                                        .foregroundStyle(.secondary)
                                        .frame(width: 16, height: 16)
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel("Share output")

                                if lastOperation == .compress && outputURL.pathExtension.lowercased() == "pipr" {
                                    Button(action: { copyRecipientNote(outputURL) }) {
                                        Image(systemName: noteCopied ? "checkmark" : "doc.on.doc")
                                            .font(.system(size: 10, weight: .medium))
                                            .foregroundStyle(noteCopied ? .green : .secondary)
                                            .frame(width: 16, height: 16)
                                    }
                                    .buttonStyle(.plain)
                                    .animation(.easeInOut(duration: 0.14), value: noteCopied)
                                    .accessibilityLabel(noteCopied ? "Recipient note copied" : "Copy recipient note")
                                }
                            }
                        }
                        .draggable(outputURL)
                        .transition(stateTransition)
                    case .failed(let message):
                        VStack(spacing: 8) {
                            Image(systemName: "exclamationmark").font(.system(size: 52, weight: .light)).foregroundStyle(.red)
                            Text(message).font(.caption).foregroundStyle(.secondary).lineLimit(2).multilineTextAlignment(.center).frame(maxWidth: 290)
                        }
                        .transition(stateTransition)
                    }
                }
                .frame(height: 112)
                .animation(stateAnimation, value: state)

                VStack(spacing: 8) {
                    ModeSelector(mode: $mode)
                    HStack(spacing: 6) {
                        FormatSelector(format: $format)
                        Button(action: { encrypt.toggle(); if encrypt { format = .pipr } }) {
                            Image(systemName: encrypt ? "lock.fill" : "lock.open")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(encrypt ? .primary : .secondary)
                                .frame(width: 20, height: 20)
                                .background(Capsule().fill(Color.primary.opacity(encrypt ? 0.15 : 0.0001)))
                        }
                        .buttonStyle(.plain)
                        .animation(.easeOut(duration: 0.14), value: encrypt)
                        .disabled(format == .zip)
                        .opacity(format == .zip ? 0.3 : 1)
                        .accessibilityLabel(encrypt ? "Encryption on" : "Encryption off")
                    }
                }
                .opacity(extractionInterface ? 0 : (controlsUnavailable ? 0.45 : 1))
                .allowsHitTesting(!extractionInterface && !controlsUnavailable)
                .disabled(extractionInterface || controlsUnavailable)
                .animation(.easeInOut(duration: 0.18), value: controlsUnavailable || extractionInterface)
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
        .animation(.easeOut(duration: 0.15), value: targeted)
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
        .onChange(of: format) { newFormat in
            if newFormat == .zip { encrypt = false }
            if newFormat == .zip, case .done(_, _, let outputURL) = state, canConvertFinishedResult {
                DispatchQueue.main.async { handle([outputURL], operation: .convertToZip) }
            }
        }
        .onAppear {
            PiprIntegrationCenter.shared.installWorkHandler { request in
                handle(request.urls, operation: request.operation)
                return true
            }
        }
        .onExitCommand { if state == .working { cancelWork() } }
        .onTapGesture {
            withAnimation(stateAnimation) {
                if case .done = state { state = .idle }
                if case .failed = state { state = .idle }
            }
        }
    }

    private func hostWindow() -> NSWindow? { NSApp.keyWindow ?? NSApp.windows.first }

    private func windowButton(_ symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            ZStack {
                Circle().fill(Color(white: 0.58))
                Image(systemName: symbol).font(.system(size: 8, weight: .black)).foregroundStyle(.black.opacity(0.58)).opacity(chromeHot ? 1 : 0)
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
    @NSApplicationDelegateAdaptor(PiprAppDelegate.self) private var appDelegate

    var body: some Scene {
        Window("pipr", id: "main") { ContentView() }
            .windowStyle(.hiddenTitleBar)
            .windowResizability(.contentSize)
    }
}
