import AppKit

// MARK: - Integration boundary
//
// This file deliberately does not know about ContentView, Runner, or any
// SwiftUI view state.  The app UI installs one small work handler here; the
// Services/open-url/menu-bar integration only constructs value-type requests.
// That keeps this implementation compilable without copying or owning UI logic.

enum PiprIntegrationOperation: String, Equatable {
    case compress
    case extract
    case convertToZip
}

enum PiprIntegrationSource: String, Equatable {
    case finderService
    case launchServicesOpen
    case reopen
    case menuBar
    case programmatic
}

struct PiprWorkRequest: Equatable {
    var urls: [URL]
    var operation: PiprIntegrationOperation
    var source: PiprIntegrationSource
    var userData: String?
    var createdAt: Date

    init(
        urls: [URL],
        operation: PiprIntegrationOperation,
        source: PiprIntegrationSource,
        userData: String? = nil,
        createdAt: Date = Date()
    ) {
        self.urls = urls
        self.operation = operation
        self.source = source
        self.userData = userData
        self.createdAt = createdAt
    }
}

/// Minimal interface the owning UI implements.  Return true when the request
/// was accepted or queued by the UI; return false to leave it pending here.
protocol PiprWorkHandling: AnyObject {
    @discardableResult
    func handlePiprWork(_ request: PiprWorkRequest) -> Bool
}

/// Closure adapter so the UI owner can register a narrow `[URL]`-oriented
/// bridge without exposing its concrete view types to AppKit integration.
final class PiprClosureWorkHandler: PiprWorkHandling {
    private let closure: (PiprWorkRequest) -> Bool

    init(_ closure: @escaping (PiprWorkRequest) -> Bool) {
        self.closure = closure
    }

    @discardableResult
    func handlePiprWork(_ request: PiprWorkRequest) -> Bool {
        closure(request)
    }
}

enum PiprArchiveClassifier {
    // The current product binary deliberately treats both formats as inputs to
    // its extraction path.  Keep this policy in one place so Services,
    // LaunchServices, and the UI do not develop divergent extension lists.
    static let archiveExtensions: Set<String> = ["pipr", "zip"]

    static func isArchive(_ url: URL) -> Bool {
        archiveExtensions.contains(url.pathExtension.lowercased())
    }

    /// Matches the app's existing behavior: a homogeneous archive selection is
    /// extraction; any other file/folder selection is compression input.
    static func operationForAutomaticOpen(_ urls: [URL]) -> PiprIntegrationOperation {
        !urls.isEmpty && urls.allSatisfy(isArchive) ? .extract : .compress
    }
}

final class PiprIntegrationCenter: NSObject {
    static let shared = PiprIntegrationCenter()

    private let stateLock = NSLock()
    private var workHandler: PiprWorkHandling?
    private var pendingRequests: [PiprWorkRequest] = []
    private let maximumPendingRequests = 64

    private override init() {
        super.init()
    }

    /// The integration center retains the handler for process lifetime, just
    /// as it retains Services.  The handler itself should weakly capture any
    /// UI owner if that owner has a shorter lifetime.
    func setWorkHandler(_ handler: PiprWorkHandling?) {
        stateLock.lock()
        workHandler = handler
        stateLock.unlock()

        DispatchQueue.main.async { [weak self] in
            self?.flushPendingRequests()
        }
    }

    @discardableResult
    func installWorkHandler(_ closure: @escaping (PiprWorkRequest) -> Bool) -> PiprClosureWorkHandler {
        let handler = PiprClosureWorkHandler(closure)
        setWorkHandler(handler)
        return handler
    }

    var pendingRequestCount: Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return pendingRequests.count
    }

    @discardableResult
    func submitFiles(
        _ urls: [URL],
        operation: PiprIntegrationOperation,
        source: PiprIntegrationSource,
        userData: String? = nil
    ) -> Bool {
        submit(PiprWorkRequest(urls: urls, operation: operation, source: source, userData: userData))
    }

    /// Validates and normalizes synchronously, then routes on the main queue.
    /// A request with no file URLs is rejected.  If no UI handler is installed
    /// yet, the request remains in a small FIFO pending queue rather than being
    /// dropped during application launch.
    @discardableResult
    func submit(_ request: PiprWorkRequest) -> Bool {
        let normalizedURLs = Self.normalizedFileURLs(request.urls)
        guard !normalizedURLs.isEmpty else { return false }

        let normalizedRequest = PiprWorkRequest(
            urls: normalizedURLs,
            operation: request.operation,
            source: request.source,
            userData: request.userData,
            createdAt: request.createdAt
        )

        if Thread.isMainThread {
            routeOnMain(normalizedRequest)
        } else {
            DispatchQueue.main.async { [weak self] in
                self?.routeOnMain(normalizedRequest)
            }
        }
        return true
    }

    func flushPendingRequests() {
        assert(Thread.isMainThread, "PiprIntegrationCenter.flushPendingRequests must run on the main thread")

        while true {
            stateLock.lock()
            guard let handler = workHandler, !pendingRequests.isEmpty else {
                stateLock.unlock()
                return
            }
            let request = pendingRequests.removeFirst()
            stateLock.unlock()

            if !handler.handlePiprWork(request) {
                stateLock.lock()
                pendingRequests.insert(request, at: 0)
                stateLock.unlock()
                return
            }
        }
    }

    private func routeOnMain(_ request: PiprWorkRequest) {
        PiprApplicationActivation.activate()

        stateLock.lock()
        let handler = workHandler
        stateLock.unlock()

        if let handler, handler.handlePiprWork(request) {
            return
        }

        stateLock.lock()
        pendingRequests.append(request)
        if pendingRequests.count > maximumPendingRequests {
            pendingRequests.removeFirst(pendingRequests.count - maximumPendingRequests)
        }
        stateLock.unlock()
    }

    static func normalizedFileURLs(_ urls: [URL]) -> [URL] {
        var seenPaths = Set<String>()
        var normalized: [URL] = []
        normalized.reserveCapacity(urls.count)

        for url in urls where url.isFileURL {
            // Do not resolve symlinks: the compressor/extractor should see the
            // user-selected item, including its intentional symlink semantics.
            let standardized = url.standardizedFileURL
            let key = standardized.path
            if seenPaths.insert(key).inserted {
                normalized.append(standardized)
            }
        }
        return normalized
    }
}

enum PiprApplicationActivation {
    static func activate() {
        let application = NSApplication.shared
        if #available(macOS 14.0, *) {
            application.activate()
        } else {
            application.activate(ignoringOtherApps: true)
        }
    }
}

// MARK: - Progress boundary

enum PiprProgressPhase: String, Equatable {
    case idle
    case running
    case finished
    case failed
    case cancelled
}

struct PiprProgressSnapshot: Equatable {
    var phase: PiprProgressPhase
    var operation: PiprIntegrationOperation?
    /// Nil means indeterminate.  Non-nil values are clamped to 0...1.
    var fractionCompleted: Double?
    var statusText: String
    var itemCount: Int

    static let idle = PiprProgressSnapshot(
        phase: .idle,
        operation: nil,
        fractionCompleted: nil,
        statusText: "",
        itemCount: 0
    )

    init(
        phase: PiprProgressPhase,
        operation: PiprIntegrationOperation?,
        fractionCompleted: Double?,
        statusText: String,
        itemCount: Int
    ) {
        self.phase = phase
        self.operation = operation
        if let fractionCompleted {
            self.fractionCompleted = min(1, max(0, fractionCompleted))
        } else {
            self.fractionCompleted = nil
        }
        self.statusText = statusText
        self.itemCount = max(0, itemCount)
    }

    var isActive: Bool { phase == .running }
    var isVisible: Bool { phase != .idle }
}

/// Small observer hub owned by integration, not by the UI.  The compression
/// UI publishes snapshots; menu-bar/Dock hooks observe them.  This is all the
/// shared progress state the integration requires.
final class PiprProgressCenter: NSObject {
    static let shared = PiprProgressCenter()

    private let observersLock = NSLock()
    private var observers: [UUID: (PiprProgressSnapshot) -> Void] = [:]

    private(set) var snapshot: PiprProgressSnapshot = .idle

    private override init() {
        super.init()
    }

    @discardableResult
    func addObserver(_ observer: @escaping (PiprProgressSnapshot) -> Void) -> UUID {
        let token = UUID()
        observersLock.lock()
        observers[token] = observer
        observersLock.unlock()

        if Thread.isMainThread {
            observer(snapshot)
        } else {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                observer(self.snapshot)
            }
        }
        return token
    }

    func removeObserver(_ token: UUID) {
        observersLock.lock()
        observers.removeValue(forKey: token)
        observersLock.unlock()
    }

    func publish(_ newSnapshot: PiprProgressSnapshot) {
        if Thread.isMainThread {
            publishOnMain(newSnapshot)
        } else {
            DispatchQueue.main.async { [weak self] in
                self?.publishOnMain(newSnapshot)
            }
        }
    }

    func publishIdle() {
        publish(.idle)
    }

    func publishRunning(
        operation: PiprIntegrationOperation,
        fractionCompleted: Double? = nil,
        statusText: String = "Working",
        itemCount: Int = 1
    ) {
        publish(PiprProgressSnapshot(
            phase: .running,
            operation: operation,
            fractionCompleted: fractionCompleted,
            statusText: statusText,
            itemCount: itemCount
        ))
    }

    func publishFinished(operation: PiprIntegrationOperation, statusText: String = "Complete", itemCount: Int = 1) {
        publish(PiprProgressSnapshot(
            phase: .finished,
            operation: operation,
            fractionCompleted: 1,
            statusText: statusText,
            itemCount: itemCount
        ))
    }

    func publishFailed(operation: PiprIntegrationOperation, statusText: String, itemCount: Int = 1) {
        publish(PiprProgressSnapshot(
            phase: .failed,
            operation: operation,
            fractionCompleted: nil,
            statusText: statusText,
            itemCount: itemCount
        ))
    }

    func publishCancelled(operation: PiprIntegrationOperation, statusText: String = "Cancelled", itemCount: Int = 1) {
        publish(PiprProgressSnapshot(
            phase: .cancelled,
            operation: operation,
            fractionCompleted: nil,
            statusText: statusText,
            itemCount: itemCount
        ))
    }

    private func publishOnMain(_ newSnapshot: PiprProgressSnapshot) {
        snapshot = newSnapshot

        observersLock.lock()
        let observerList = observers.values.map { $0 }
        observersLock.unlock()

        for observer in observerList {
            observer(newSnapshot)
        }
    }
}
