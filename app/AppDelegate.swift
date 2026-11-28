import AppKit

// MARK: - Application delegate integration
//
// SwiftUI's `.onOpenURL` only covers URL open events after a scene is alive.
// LaunchServices can instead deliver `openFile(s)` very early in process
// startup.  This delegate accepts every variant and funnels normalized file
// URLs into PiprIntegrationCenter, where they remain pending until the UI
// installs its narrow work handler.

final class PiprAppDelegate: NSObject, NSApplicationDelegate {
    private let integrationCenter = PiprIntegrationCenter.shared
    private lazy var servicesProvider = PiprServicesProvider(integrationCenter: integrationCenter)

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.servicesProvider = servicesProvider
        NSUpdateDynamicServices()

        integrationCenter.flushPendingRequests()
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let provider = NSApp.servicesProvider as? PiprServicesProvider, provider === servicesProvider {
            NSApp.servicesProvider = nil
        }
    }

    // MARK: Open URLs/files

    /// Modern LaunchServices entry point.  Non-file URLs are deliberately
    /// ignored: no custom URL scheme is registered by this prototype.
    func application(_ application: NSApplication, open urls: [URL]) {
        routeOpenURLs(urls)
    }

    /// Legacy single-file AppleEvent path still used by some `open` clients.
    func application(_ sender: NSApplication, openFile filename: String) -> Bool {
        routeOpenURLs([URL(fileURLWithPath: filename)])
    }

    /// Legacy multi-file AppleEvent path.  Reply explicitly so the caller is
    /// not left waiting when a selection contains only non-file URLs.
    func application(_ sender: NSApplication, openFiles filenames: [String]) {
        let accepted = routeOpenURLs(filenames.map { URL(fileURLWithPath: $0) })
        sender.reply(toOpenOrPrint: accepted ? .success : .failure)
    }

    func applicationShouldOpenUntitledFile(_ sender: NSApplication) -> Bool {
        false
    }

    /// Preserve the standard single-window reopen behavior: if the user closed
    /// the visible window, allow the scene system to recreate it; otherwise a
    /// Dock click merely activates the existing window.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        !flag
    }

    @discardableResult
    private func routeOpenURLs(_ urls: [URL]) -> Bool {
        let fileURLs = PiprIntegrationCenter.normalizedFileURLs(urls)
        guard !fileURLs.isEmpty else { return false }

        return integrationCenter.submit(PiprWorkRequest(
            urls: fileURLs,
            operation: PiprArchiveClassifier.operationForAutomaticOpen(fileURLs),
            source: .launchServicesOpen
        ))
    }
}
