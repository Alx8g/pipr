import SwiftUI
import AppKit
import UniformTypeIdentifiers

enum CompressMode: String, CaseIterable, Identifiable {
    case fast, auto, smallest
    var id: String { rawValue }
    var title: String {
        switch self {
        case .fast: return "Fast"
        case .auto: return "Auto"
        case .smallest: return "Smallest"
        }
    }
}

enum WorkState: Equatable {
    case idle
    case working
    case done(inputBytes: UInt64, outputBytes: UInt64, outputURL: URL)
    case failed(String)
}

enum PiprError: LocalizedError {
    case processFailed(String)
    case missingOutput
    var errorDescription: String? {
        switch self {
        case .processFailed(let s): return s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "Couldn’t complete." : s.trimmingCharacters(in: .whitespacesAndNewlines)
        case .missingOutput: return "Couldn’t complete."
        }
    }
}

struct DropPayload: Equatable {
    var urls: [URL]
}

final class Runner {
    static let shared = Runner()
    private var task: Process?
    private let taskLock = NSLock()
    private let workQueue = DispatchQueue(label: "pipr.runner.serial")

    func cancel() {
        taskLock.lock()
        let current = task
        taskLock.unlock()
        current?.terminate()
    }

    private func executable() throws -> URL {
        if let u = Bundle.main.resourceURL?.appendingPathComponent("pipr"), FileManager.default.fileExists(atPath: u.path) { return u }
        throw PiprError.processFailed("Compressor missing.")
    }

    private func unique(_ url: URL) -> URL {
        if !FileManager.default.fileExists(atPath: url.path) { return url }
        let dir = url.deletingLastPathComponent()
        let base = url.deletingPathExtension().lastPathComponent
        let ext = url.pathExtension
        for i in 2...999 {
            let name = ext.isEmpty ? "\(base) \(i)" : "\(base) \(i).\(ext)"
            let candidate = dir.appendingPathComponent(name)
            if !FileManager.default.fileExists(atPath: candidate.path) { return candidate }
        }
        return url
    }

    private func size(of url: URL) -> UInt64 {
        var total: UInt64 = 0
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue {
            return (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? UInt64) ?? 0
        }
        if let e = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey], options: [.skipsHiddenFiles]) {
            for case let u as URL in e {
                if let v = try? u.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), v.isRegularFile == true {
                    total += UInt64(v.fileSize ?? 0)
                }
            }
        }
        return total
    }

    private func run(_ arguments: [String]) throws {
        let p = Process()
        let err = Pipe()
        p.executableURL = try executable()
        p.arguments = arguments
        p.standardError = err
        p.standardOutput = FileHandle.nullDevice
        taskLock.lock()
        task = p
        taskLock.unlock()
        try p.run()
        p.waitUntilExit()
        taskLock.lock()
        task = nil
        taskLock.unlock()
        let data = err.fileHandleForReading.readDataToEndOfFile()
        if p.terminationStatus != 0 {
            throw PiprError.processFailed(String(data: data, encoding: .utf8) ?? "Couldn’t complete.")
        }
    }

    func process(_ input: [URL], mode: CompressMode) throws -> WorkState {
        try workQueue.sync { try processLocked(input, mode: mode) }
    }

    private func processLocked(_ input: [URL], mode: CompressMode) throws -> WorkState {
        let urls = input.filter { $0.isFileURL }
        guard let first = urls.first else { throw PiprError.missingOutput }
        let fm = FileManager.default
        if urls.allSatisfy({ $0.pathExtension.lowercased() == "pipr" }) {
            var inputBytes: UInt64 = 0
            var outputBytes: UInt64 = 0
            var firstOutput = urls[0].deletingPathExtension()
            for archive in urls {
                let out = unique(archive.deletingPathExtension())
                try run(["d", "-q", "-f", archive.path, out.path])
                guard fm.fileExists(atPath: out.path) else { throw PiprError.missingOutput }
                inputBytes += size(of: archive)
                outputBytes += size(of: out)
                if archive == urls[0] { firstOutput = out }
            }
            return .done(inputBytes: inputBytes, outputBytes: outputBytes, outputURL: firstOutput)
        }

        let dir = first.deletingLastPathComponent()
        let base: String
        if urls.count == 1 {
            base = first.deletingPathExtension().lastPathComponent
        } else {
            base = "Archive"
        }
        let out = unique(dir.appendingPathComponent(base + ".pipr"))
        var args = ["c", "-q", "-f", "--mode", mode.rawValue, "-o", out.path]
        args.append(contentsOf: urls.map(\.path))
        try run(args)
        guard fm.fileExists(atPath: out.path) else { throw PiprError.missingOutput }
        let inputBytes = urls.reduce(UInt64(0)) { $0 + size(of: $1) }
        let outputBytes = size(of: out)
        return .done(inputBytes: inputBytes, outputBytes: outputBytes, outputURL: out)
    }
}

struct ContentView: View {
    @State private var mode: CompressMode = .auto
    @State private var state: WorkState = .idle
    @State private var targeted = false
    @State private var cancelRequested = false
    @State private var queued: [URL] = []

    private func bytes(_ n: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .file)
    }

    private func handle(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        if state == .working {
            queued.append(contentsOf: urls)
            return
        }
        cancelRequested = false
        state = .working
        let selected = mode
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let result = try Runner.shared.process(urls, mode: selected)
                DispatchQueue.main.async {
                    withAnimation(.spring(response: 0.35, dampingFraction: 0.75)) { state = result }
                    if !queued.isEmpty {
                        let next = queued
                        queued.removeAll()
                        handle(next)
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    withAnimation(.spring(response: 0.35, dampingFraction: 0.75)) { state = cancelRequested ? .idle : .failed(error.localizedDescription) }
                    if !cancelRequested && !queued.isEmpty {
                        let next = queued
                        queued.removeAll()
                        handle(next)
                    } else if cancelRequested {
                        queued.removeAll()
                    }
                }
            }
        }
    }

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .fill(.ultraThinMaterial)
                .overlay(
                    RoundedRectangle(cornerRadius: 28, style: .continuous)
                        .strokeBorder(targeted ? Color.accentColor : Color.white.opacity(0.16), lineWidth: targeted ? 2 : 1)
                )
                .shadow(color: .black.opacity(targeted ? 0.18 : 0.08), radius: targeted ? 18 : 10, y: 4)

            VStack(spacing: 18) {
                Group {
                    switch state {
                    case .idle:
                        Image(systemName: "arrow.down.doc.fill")
                            .font(.system(size: 72, weight: .light))
                            .symbolRenderingMode(.hierarchical)
                            .foregroundStyle(.primary)
                            .transition(.scale.combined(with: .opacity))
                    case .working:
                        VStack(spacing: 10) {
                            ProgressView()
                                .controlSize(.large)
                                .scaleEffect(1.25)
                            Button { cancelRequested = true; queued.removeAll(); Runner.shared.cancel() } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .font(.title2)
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Cancel")
                        }
                        .frame(height: 76)
                        .transition(.opacity)
                    case .done(let inputBytes, let outputBytes, _):
                        VStack(spacing: 12) {
                            Image(systemName: "checkmark")
                                .font(.system(size: 54, weight: .light))
                                .foregroundStyle(.green)
                            HStack(spacing: 8) {
                                Text(bytes(inputBytes))
                                Image(systemName: "arrow.right")
                                Text(bytes(outputBytes))
                                    .fontWeight(.semibold)
                            }
                            .font(.title3)
                            .foregroundStyle(.primary)
                        }
                        .transition(.scale.combined(with: .opacity))
                    case .failed(let message):
                        VStack(spacing: 8) {
                            Image(systemName: "exclamationmark")
                                .font(.system(size: 52, weight: .light))
                                .foregroundStyle(.red)
                            Text(message)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                                .multilineTextAlignment(.center)
                                .frame(maxWidth: 290)
                        }
                        .transition(.scale.combined(with: .opacity))
                    }
                }

                Picker("", selection: $mode) {
                    ForEach(CompressMode.allCases) { m in Text(m.title).tag(m) }
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(width: 250)
                .disabled(state == .working)
                .opacity(state == .working ? 0.45 : 1)
            }
            .padding(28)
        }
        .padding(22)
        .frame(width: 420, height: 320)
        .background(Color(nsColor: .windowBackgroundColor))
        .accessibilityLabel("Compression drop area")
        .onDrop(of: [UTType.fileURL], isTargeted: $targeted) { providers in
            loadURLs(providers) { handle($0) }
            return true
        }
        .onOpenURL { handle([$0]) }
        .onExitCommand { if state == .working { cancelRequested = true; queued.removeAll(); Runner.shared.cancel() } }
        .onTapGesture {
            if case .done = state { state = .idle }
            if case .failed = state { state = .idle }
        }
    }

    private func loadURLs(_ providers: [NSItemProvider], completion: @escaping ([URL]) -> Void) {
        let group = DispatchGroup()
        var urls: [URL] = []
        let lock = NSLock()
        for provider in providers {
            group.enter()
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                defer { group.leave() }
                var url: URL?
                if let u = item as? URL { url = u }
                else if let data = item as? Data { url = URL(dataRepresentation: data, relativeTo: nil) }
                if let url {
                    lock.lock(); urls.append(url); lock.unlock()
                }
            }
        }
        group.notify(queue: .main) { completion(urls) }
    }
}

@main
struct PiprApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
    }
}
