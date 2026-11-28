import AppKit
import UniformTypeIdentifiers

// MARK: - Finder Services provider
//
// The selectors below intentionally match the NSMessage strings documented in
// IntegrationNotes.swift.  Services are submitted asynchronously to the app's
// normal work pipeline; these methods validate input and return immediately,
// which avoids blocking the caller in Finder for the duration of compression.

enum PiprServiceError: LocalizedError {
    case noFileURLs
    case extractionRequiresArchives
    case requestRejected

    var errorDescription: String? {
        switch self {
        case .noFileURLs:
            return "The selection did not contain any file or folder URLs."
        case .extractionRequiresArchives:
            return "Extract with pipr accepts only .pipr and .zip archives."
        case .requestRejected:
            return "pipr could not accept the selected files."
        }
    }
}

final class PiprServicesProvider: NSObject {
    private let integrationCenter: PiprIntegrationCenter

    init(integrationCenter: PiprIntegrationCenter = .shared) {
        self.integrationCenter = integrationCenter
        super.init()
    }

    @objc(compressWithPipr:userData:error:)
    func compressWithPipr(
        _ pasteboard: NSPasteboard,
        userData: String?,
        error errorPointer: AutoreleasingUnsafeMutablePointer<NSString?>
    ) {
        handleService(pasteboard, operation: .compress, userData: userData, errorPointer: errorPointer)
    }

    @objc(extractWithPipr:userData:error:)
    func extractWithPipr(
        _ pasteboard: NSPasteboard,
        userData: String?,
        error errorPointer: AutoreleasingUnsafeMutablePointer<NSString?>
    ) {
        handleService(pasteboard, operation: .extract, userData: userData, errorPointer: errorPointer)
    }

    private func handleService(
        _ pasteboard: NSPasteboard,
        operation: PiprIntegrationOperation,
        userData: String?,
        errorPointer: AutoreleasingUnsafeMutablePointer<NSString?>
    ) {
        do {
            let urls = try Self.fileURLs(from: pasteboard)
            if operation == .extract, !urls.allSatisfy(PiprArchiveClassifier.isArchive) {
                throw PiprServiceError.extractionRequiresArchives
            }

            let accepted = integrationCenter.submit(PiprWorkRequest(
                urls: urls,
                operation: operation,
                source: .finderService,
                userData: userData
            ))
            guard accepted else { throw PiprServiceError.requestRejected }
        } catch {
            errorPointer.pointee = error.localizedDescription as NSString
        }
    }

    /// Reads modern file-url objects first, then legacy Finder pasteboard
    /// representations.  Older Services clients often provide only
    /// NSFilenamesPboardType even when the declaration uses public.file-url.
    static func fileURLs(from pasteboard: NSPasteboard) throws -> [URL] {
        var urls: [URL] = []

        if let objects = pasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        ) {
            for object in objects {
                if let url = object as? URL, url.isFileURL {
                    urls.append(url)
                } else if let nsurl = object as? NSURL, nsurl.isFileURL {
                    urls.append(nsurl as URL)
                }
            }
        }

        if urls.isEmpty {
            let legacyType = NSPasteboard.PasteboardType("NSFilenamesPboardType")
            if let propertyList = pasteboard.propertyList(forType: legacyType) as? [Any] {
                for case let path as String in propertyList {
                    urls.append(urlFromPasteboardPath(path))
                }
            }
        }

        if urls.isEmpty, let data = pasteboard.data(forType: NSPasteboard.PasteboardType(UTType.fileURL.identifier)),
           let url = URL(dataRepresentation: data, relativeTo: nil), url.isFileURL {
            urls.append(url)
        }

        if urls.isEmpty, let text = pasteboard.string(forType: .string) {
            // A final compatibility fallback for clients that serialize file
            // paths as newline-separated text.  Ordinary text is ignored unless
            // it names existing file-system objects.
            for line in text.split(whereSeparator: \.isNewline) {
                let path = String(line)
                if FileManager.default.fileExists(atPath: path) {
                    urls.append(URL(fileURLWithPath: path))
                }
            }
        }

        let normalized = PiprIntegrationCenter.normalizedFileURLs(urls)
        guard !normalized.isEmpty else { throw PiprServiceError.noFileURLs }
        return normalized
    }

    private static func urlFromPasteboardPath(_ value: String) -> URL {
        if value.hasPrefix("file://"), let url = URL(string: value), url.isFileURL {
            return url
        }
        return URL(fileURLWithPath: value)
    }
}
