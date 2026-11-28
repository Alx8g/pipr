import AppKit
import QuickLookUI

// MARK: - PPR2 metadata parser
//
// This parser is intentionally bounded: it reads at most 334 bytes (the fixed
// 78-byte PPR2 header plus the maximum one-byte-length filename metadata).
// It never decompresses a payload and never holds the file open after parsing.
// That makes it appropriate for a Quick Look extension, where input must be
// treated as untrusted and preview latency matters.

enum PiprPPR2MetadataError: LocalizedError {
    case notRegularFile
    case truncatedHeader
    case invalidMagic
    case unsupportedVersion(UInt8)
    case unsupportedFlags
    case unsupportedBackend(UInt8)
    case truncatedFilenameMetadata
    case emptyFilenameMetadata
    case unsafeFilenameMetadata
    case headerCRCMismatch
    case inconsistentFilterMetadata
    case invalidStoreLane
    case componentSizeOverflow
    case truncatedPayload
    case trailingBytes
    case unfilteredSizeMismatch

    var errorDescription: String? {
        switch self {
        case .notRegularFile:
            return "The selected item is not a regular file."
        case .truncatedHeader:
            return "The PPR2 header is truncated."
        case .invalidMagic:
            return "This is not a PPR2 archive."
        case .unsupportedVersion(let version):
            return "Unsupported PPR2 container version \(version)."
        case .unsupportedFlags:
            return "The archive uses unsupported PPR2 flag bits."
        case .unsupportedBackend(let backend):
            return "Unsupported PPR2 backend id \(backend)."
        case .truncatedFilenameMetadata:
            return "The PPR2 filename metadata is truncated."
        case .emptyFilenameMetadata:
            return "The PPR2 filename metadata is empty."
        case .unsafeFilenameMetadata:
            return "The PPR2 filename metadata is unsafe or invalid."
        case .headerCRCMismatch:
            return "The PPR2 header CRC-32 does not match."
        case .inconsistentFilterMetadata:
            return "The PPR2 filter metadata flags and size are inconsistent."
        case .invalidStoreLane:
            return "The PPR2 store-lane flag is invalid for this archive."
        case .componentSizeOverflow:
            return "The PPR2 component sizes overflow."
        case .truncatedPayload:
            return "The PPR2 payload is truncated."
        case .trailingBytes:
            return "The file has trailing bytes after the PPR2 payload."
        case .unfilteredSizeMismatch:
            return "The unfiltered archive sizes do not match."
        }
    }
}

enum PiprPPR2Backend: UInt8 {
    case fast = 0
    case balanced = 1
    case ultra = 2
    case turbo = 3
    case swift = 4
    case hutter = 5

    var displayName: String {
        switch self {
        case .fast: return "fast"
        case .balanced: return "balanced"
        case .ultra: return "ultra"
        case .turbo: return "turbo"
        case .swift: return "swift"
        case .hutter: return "hutter"
        }
    }
}

struct PiprPPR2Metadata {
    var archiveURL: URL
    var fileSize: UInt64
    var containerVersion: UInt8
    var solid: Bool
    var filters: Bool
    var storeLane: Bool
    var backend: PiprPPR2Backend
    var rawSize: UInt64
    var filteredSize: UInt64
    var filterMetadataSize: UInt64
    var backendPayloadSize: UInt64
    var rawCRC32: UInt32
    var rawSHA256: Data
    var storedInputName: String?
    var metadataOffset: UInt64
    var payloadOffset: UInt64

    var kindDescription: String { solid ? "Solid multi-file archive" : "Single-file payload" }

    var rawSHA256Hex: String {
        rawSHA256.map { String(format: "%02x", $0) }.joined()
    }

    var archiveToRawRatioPercent: Double? {
        guard rawSize > 0 else { return nil }
        return Double(fileSize) * 100 / Double(rawSize)
    }

    var savingsPercent: Double? {
        guard rawSize > 0, fileSize < rawSize else { return nil }
        return Double(rawSize - fileSize) * 100 / Double(rawSize)
    }

    static func parse(url: URL) throws -> PiprPPR2Metadata {
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard values.isRegularFile == true, let fileSizeInt = values.fileSize, fileSizeInt >= 0 else {
            throw PiprPPR2MetadataError.notRegularFile
        }
        let fileSize = UInt64(fileSizeInt)
        guard fileSize >= UInt64(PiprPPR2Format.fixedHeaderSize) else {
            throw PiprPPR2MetadataError.truncatedHeader
        }

        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let bytes = handle.readData(ofLength: PiprPPR2Format.maximumProbeSize)
        guard bytes.count >= PiprPPR2Format.fixedHeaderSize else {
            throw PiprPPR2MetadataError.truncatedHeader
        }

        guard bytes[0] == 0x50, bytes[1] == 0x50, bytes[2] == 0x52, bytes[3] == 0x32 else {
            throw PiprPPR2MetadataError.invalidMagic
        }

        let version = bytes[4]
        guard version == 1 || version == 2 || version == 3 else {
            throw PiprPPR2MetadataError.unsupportedVersion(version)
        }

        let flags = bytes[5]
        let hasReservedBit = (flags & 0x80) != 0
        let hasStoreLane = (flags & PiprPPR2Format.flagStoreLane) != 0
        let hasName = (flags & PiprPPR2Format.flagName) != 0
        if hasReservedBit || (version == 1 && hasStoreLane) || (hasName && version != 3) {
            throw PiprPPR2MetadataError.unsupportedFlags
        }

        let backendBits = ((flags >> PiprPPR2Format.backendShift) & 0x03) | ((flags & PiprPPR2Format.flagBackendExtended) != 0 ? 0x04 : 0)
        guard backendBits <= 5, let backend = PiprPPR2Backend(rawValue: backendBits) else {
            throw PiprPPR2MetadataError.unsupportedBackend(backendBits)
        }

        var variableHeaderSize = 0
        var storedInputName: String?
        if hasName {
            guard bytes.count > PiprPPR2Format.fixedHeaderSize else {
                throw PiprPPR2MetadataError.truncatedFilenameMetadata
            }
            let nameLength = Int(bytes[PiprPPR2Format.fixedHeaderSize])
            guard nameLength != 0 else {
                throw PiprPPR2MetadataError.emptyFilenameMetadata
            }
            let nameStart = PiprPPR2Format.fixedHeaderSize + 1
            let nameEnd = nameStart + nameLength
            guard bytes.count >= nameEnd else {
                throw PiprPPR2MetadataError.truncatedFilenameMetadata
            }
            let nameData = bytes.subdata(in: nameStart..<nameEnd)
            guard let name = String(data: nameData, encoding: .utf8), Self.isValidStoredName(name, byteCount: nameLength) else {
                throw PiprPPR2MetadataError.unsafeFilenameMetadata
            }
            storedInputName = name
            variableHeaderSize = 1 + nameLength
        }

        var crcInput = Data()
        crcInput.append(contentsOf: bytes[0..<74])
        if variableHeaderSize != 0 {
            crcInput.append(contentsOf: bytes[PiprPPR2Format.fixedHeaderSize..<(PiprPPR2Format.fixedHeaderSize + variableHeaderSize)])
        }
        let storedHeaderCRC = Self.loadUInt32LE(bytes, offset: 74)
        guard PiprCRC32.compute(crcInput) == storedHeaderCRC else {
            throw PiprPPR2MetadataError.headerCRCMismatch
        }

        let solid = (flags & PiprPPR2Format.flagSolid) != 0
        let filters = (flags & PiprPPR2Format.flagFilters) != 0
        let rawSize = Self.loadUInt64LE(bytes, offset: 6)
        let rawSHA256 = bytes.subdata(in: 14..<46)
        let rawCRC32 = Self.loadUInt32LE(bytes, offset: 46)
        let filteredSize = Self.loadUInt64LE(bytes, offset: 50)
        let filterMetadataSize = Self.loadUInt64LE(bytes, offset: 58)
        let backendPayloadSize = Self.loadUInt64LE(bytes, offset: 66)

        if (!filters && filterMetadataSize != 0) || (filters && filterMetadataSize == 0) {
            throw PiprPPR2MetadataError.inconsistentFilterMetadata
        }
        if hasStoreLane && (!solid || filters) {
            throw PiprPPR2MetadataError.invalidStoreLane
        }

        let fixedHeaderSize = UInt64(PiprPPR2Format.fixedHeaderSize + variableHeaderSize)
        if filterMetadataSize > UInt64.max - fixedHeaderSize ||
            backendPayloadSize > UInt64.max - fixedHeaderSize - filterMetadataSize {
            throw PiprPPR2MetadataError.componentSizeOverflow
        }
        let expectedFileSize = fixedHeaderSize + filterMetadataSize + backendPayloadSize
        if hasStoreLane {
            if expectedFileSize > fileSize {
                throw PiprPPR2MetadataError.truncatedPayload
            }
        } else if expectedFileSize != fileSize {
            throw expectedFileSize < fileSize ? PiprPPR2MetadataError.trailingBytes : PiprPPR2MetadataError.truncatedPayload
        }
        if !filters && filteredSize != rawSize {
            throw PiprPPR2MetadataError.unfilteredSizeMismatch
        }

        return PiprPPR2Metadata(
            archiveURL: url,
            fileSize: fileSize,
            containerVersion: version,
            solid: solid,
            filters: filters,
            storeLane: hasStoreLane,
            backend: backend,
            rawSize: rawSize,
            filteredSize: filteredSize,
            filterMetadataSize: filterMetadataSize,
            backendPayloadSize: backendPayloadSize,
            rawCRC32: rawCRC32,
            rawSHA256: rawSHA256,
            storedInputName: storedInputName,
            metadataOffset: fixedHeaderSize,
            payloadOffset: fixedHeaderSize + filterMetadataSize
        )
    }

    static func isEncryptedContainer(_ url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url),
              let bytes = try? handle.read(upToCount: 4) else { return false }
        try? handle.close()
        return bytes == Data([0x50, 0x50, 0x52, 0x58])
    }

    private static func isValidStoredName(_ name: String, byteCount: Int) -> Bool {
        guard !name.isEmpty, byteCount <= 255, name != ".", name != ".." else { return false }
        guard !name.contains("/") else { return false }
        return !name.unicodeScalars.contains { $0.value == 0 }
    }

    private static func loadUInt32LE(_ data: Data, offset: Int) -> UInt32 {
        var value: UInt32 = 0
        for index in 0..<4 {
            value |= UInt32(data[offset + index]) << UInt32(index * 8)
        }
        return value
    }

    private static func loadUInt64LE(_ data: Data, offset: Int) -> UInt64 {
        var value: UInt64 = 0
        for index in 0..<8 {
            value |= UInt64(data[offset + index]) << UInt64(index * 8)
        }
        return value
    }
}

private enum PiprPPR2Format {
    static let fixedHeaderSize = 78
    static let maximumProbeSize = fixedHeaderSize + 1 + 255

    static let flagSolid: UInt8 = 1 << 0
    static let flagFilters: UInt8 = 1 << 1
    static let backendShift: UInt8 = 2
    static let flagStoreLane: UInt8 = 1 << 4
    static let flagBackendExtended: UInt8 = 1 << 5
    static let flagName: UInt8 = 1 << 6
}

private enum PiprCRC32 {
    private static let table: [UInt32] = (0...255).map { value in
        var crc = UInt32(value)
        for _ in 0..<8 {
            crc = (crc & 1) != 0 ? (0xedb88320 ^ (crc >> 1)) : (crc >> 1)
        }
        return crc
    }

    static func compute(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xffffffff
        for byte in data {
            crc = table[Int((crc ^ UInt32(byte)) & 0xff)] ^ (crc >> 8)
        }
        return crc ^ 0xffffffff
    }
}

// MARK: - AppKit metadata preview

final class PiprPPR2MetadataView: NSView {
    private let iconView = NSImageView()
    private let titleLabel = NSTextField(labelWithString: "")
    private let subtitleLabel = NSTextField(labelWithString: "")
    private let rowsStack = NSStackView()
    private let footerLabel = NSTextField(labelWithString: "")

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        setUp()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        setUp()
    }

    private func setUp() {
        wantsLayer = true

        iconView.image = NSImage(systemSymbolName: "archivebox.fill", accessibilityDescription: "pipr archive")
        iconView.contentTintColor = .controlAccentColor
        iconView.imageScaling = .scaleProportionallyUpOrDown
        iconView.translatesAutoresizingMaskIntoConstraints = false

        titleLabel.font = .systemFont(ofSize: 22, weight: .semibold)
        titleLabel.lineBreakMode = .byTruncatingMiddle
        titleLabel.maximumNumberOfLines = 1

        subtitleLabel.font = .systemFont(ofSize: 12)
        subtitleLabel.textColor = .secondaryLabelColor
        subtitleLabel.lineBreakMode = .byTruncatingTail

        let titleStack = NSStackView(views: [titleLabel, subtitleLabel])
        titleStack.orientation = .vertical
        titleStack.alignment = .leading
        titleStack.spacing = 3

        let headerStack = NSStackView(views: [iconView, titleStack])
        headerStack.orientation = .horizontal
        headerStack.alignment = .centerY
        headerStack.spacing = 14

        rowsStack.orientation = .vertical
        rowsStack.alignment = .leading
        rowsStack.spacing = 7

        footerLabel.font = .systemFont(ofSize: 11)
        footerLabel.textColor = .secondaryLabelColor
        footerLabel.maximumNumberOfLines = 2
        footerLabel.lineBreakMode = .byWordWrapping

        let rootStack = NSStackView(views: [headerStack, separator(), rowsStack, separator(), footerLabel])
        rootStack.orientation = .vertical
        rootStack.alignment = .leading
        rootStack.spacing = 14
        rootStack.translatesAutoresizingMaskIntoConstraints = false
        addSubview(rootStack)

        NSLayoutConstraint.activate([
            iconView.widthAnchor.constraint(equalToConstant: 46),
            iconView.heightAnchor.constraint(equalToConstant: 46),
            rootStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 28),
            rootStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -28),
            rootStack.topAnchor.constraint(equalTo: topAnchor, constant: 24),
            rootStack.bottomAnchor.constraint(lessThanOrEqualTo: bottomAnchor, constant: -22)
        ])

        showPlaceholder()
    }

    private func separator() -> NSView {
        let box = NSBox()
        box.boxType = .separator
        box.translatesAutoresizingMaskIntoConstraints = false
        box.widthAnchor.constraint(equalToConstant: 464).isActive = true
        return box
    }

    func showPlaceholder() {
        titleLabel.stringValue = "pipr archive"
        subtitleLabel.stringValue = "Reading PPR2 metadata"
        footerLabel.stringValue = "Only the bounded container header is read; payload data is not decompressed for this preview."
        replaceRows([])
    }

    func configure(with metadata: PiprPPR2Metadata) {
        titleLabel.stringValue = metadata.storedInputName ?? metadata.archiveURL.lastPathComponent
        subtitleLabel.stringValue = "PPR2 container • version \(metadata.containerVersion) • \(metadata.backend.displayName) backend"

        var rows: [(String, String)] = [
            ("Kind", metadata.kindDescription),
            ("Original size", Self.byteString(metadata.rawSize)),
            ("Archive size", archiveSizeDescription(metadata)),
            ("Backend payload", Self.byteString(metadata.backendPayloadSize))
        ]
        if metadata.filters {
            rows.append(("Filtered payload", Self.byteString(metadata.filteredSize)))
            rows.append(("Filter metadata", Self.byteString(metadata.filterMetadataSize)))
        }
        if metadata.storeLane {
            rows.append(("Store lane", "present"))
        }
        if let storedInputName = metadata.storedInputName {
            rows.append(("Stored name", storedInputName))
        }
        rows.append(("CRC-32", String(format: "0x%08x", metadata.rawCRC32)))
        rows.append(("SHA-256", Self.truncatedMiddle(metadata.rawSHA256Hex, head: 20, tail: 20)))

        replaceRows(rows)
        footerLabel.stringValue = "Header verified locally. File listing and payload verification require decompression and are intentionally outside this fast metadata preview."
    }

    func configureEncrypted(for url: URL) {
        titleLabel.stringValue = url.lastPathComponent
        subtitleLabel.stringValue = "Encrypted pipr archive"
        replaceRows([
            ("Archive size", Self.byteString(fileSize(url))),
            ("Encryption", "scrypt plus AES-256-GCM"),
            ("Contents", "Encrypted")
        ])
        footerLabel.stringValue = "Filenames and archive metadata are encrypted. Enter the archive password during extraction to inspect the contents."
    }

    private func fileSize(_ url: URL) -> UInt64 {
        let values = try? url.resourceValues(forKeys: [.fileSizeKey])
        return UInt64(max(0, values?.fileSize ?? 0))
    }

    func showError(_ error: Error, for url: URL) {
        titleLabel.stringValue = url.lastPathComponent
        subtitleLabel.stringValue = "Unable to read PPR2 metadata"
        replaceRows([("Error", error.localizedDescription)])
        footerLabel.stringValue = "The archive may be malformed, truncated, or written by an unsupported future format version."
    }

    private func archiveSizeDescription(_ metadata: PiprPPR2Metadata) -> String {
        var text = Self.byteString(metadata.fileSize)
        if let ratio = metadata.archiveToRawRatioPercent {
            text += String(format: " (%.1f%% of original)", ratio)
        }
        if let savings = metadata.savingsPercent {
            text += String(format: ", %.1f%% smaller", savings)
        }
        return text
    }

    private func replaceRows(_ rows: [(String, String)]) {
        for view in rowsStack.arrangedSubviews {
            rowsStack.removeArrangedSubview(view)
            view.removeFromSuperview()
        }

        for (key, value) in rows {
            let keyLabel = NSTextField(labelWithString: key)
            keyLabel.font = .systemFont(ofSize: 12)
            keyLabel.textColor = .secondaryLabelColor
            keyLabel.alignment = .right
            keyLabel.widthAnchor.constraint(equalToConstant: 118).isActive = true

            let valueLabel = NSTextField(labelWithString: value)
            valueLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
            valueLabel.textColor = .labelColor
            valueLabel.lineBreakMode = .byTruncatingMiddle
            valueLabel.maximumNumberOfLines = 1
            valueLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

            let row = NSStackView(views: [keyLabel, valueLabel])
            row.orientation = .horizontal
            row.alignment = .firstBaseline
            row.spacing = 12
            rowsStack.addArrangedSubview(row)
        }
    }

    private static func byteString(_ count: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: count), countStyle: .file)
    }

    private static func truncatedMiddle(_ string: String, head: Int, tail: Int) -> String {
        guard string.count > head + tail + 1 else { return string }
        return String(string.prefix(head)) + "…" + String(string.suffix(tail))
    }
}

// MARK: - Quick Look preview controller
//
// Design: view-based, AppKit-native, and metadata-only.  No Electron, no
// embedded web view, and no privileged helper are involved.  For a production
// extension this file belongs in a Quick Look Preview Extension target; the
// extension Info.plist contract is documented in IntegrationNotes.swift.

final class PiprQuickLookPreviewViewController: NSViewController, QLPreviewingController {
    private var metadataView: PiprPPR2MetadataView? {
        view as? PiprPPR2MetadataView
    }

    override func loadView() {
        let size = NSSize(width: 520, height: 430)
        view = PiprPPR2MetadataView(frame: NSRect(origin: .zero, size: size))
        preferredContentSize = size
    }

    func preparePreviewOfFile(at url: URL, completionHandler: @escaping (Error?) -> Void) {
        metadataView?.showPlaceholder()

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                if PiprPPR2Metadata.isEncryptedContainer(url) {
                    DispatchQueue.main.async { [weak self] in
                        self?.metadataView?.configureEncrypted(for: url)
                        completionHandler(nil)
                    }
                    return
                }
                let metadata = try PiprPPR2Metadata.parse(url: url)
                DispatchQueue.main.async { [weak self] in
                    self?.metadataView?.configure(with: metadata)
                    completionHandler(nil)
                }
            } catch {
                DispatchQueue.main.async { [weak self] in
                    self?.metadataView?.showError(error, for: url)
                    completionHandler(error)
                }
            }
        }
    }
}
