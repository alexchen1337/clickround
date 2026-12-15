import CClickroundShims
import Foundation

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

public let RING_MAGIC: UInt32 = 0x524B4C43
public let RING_VERSION: UInt32 = 1
public let RING_SLOT_COUNT: UInt32 = 3
public let RING_HEADER_BYTES: Int = 256
public let SLOT_HEADER_BYTES: Int = 64

public let FLAG_HUMAN_OVERRIDE: UInt32 = 1
public let FLAG_STREAM_RUNNING: UInt32 = 2

public let PIXEL_FORMAT_RGB888: UInt32 = 1
public let PIXEL_FORMAT_BGRA8888: UInt32 = 2

public struct RingHeader: Sendable, Equatable {
    public var magic: UInt32
    public var version: UInt32
    public var slotCount: UInt32
    public var slotStride: UInt32
    public var writeSeq: UInt64
    public var latestSlot: UInt32
    public var flags: UInt32
    public var reserved0: UInt64
    public var reserved1: UInt64
    public var reserved2: UInt64
    public var reserved3: UInt64

    public init(
        magic: UInt32 = RING_MAGIC,
        version: UInt32 = RING_VERSION,
        slotCount: UInt32 = RING_SLOT_COUNT,
        slotStride: UInt32 = 0,
        writeSeq: UInt64 = 0,
        latestSlot: UInt32 = 0,
        flags: UInt32 = 0,
        reserved0: UInt64 = 0,
        reserved1: UInt64 = 0,
        reserved2: UInt64 = 0,
        reserved3: UInt64 = 0
    ) {
        self.magic = magic
        self.version = version
        self.slotCount = slotCount
        self.slotStride = slotStride
        self.writeSeq = writeSeq
        self.latestSlot = latestSlot
        self.flags = flags
        self.reserved0 = reserved0
        self.reserved1 = reserved1
        self.reserved2 = reserved2
        self.reserved3 = reserved3
    }
}

public struct SlotHeader: Sendable, Equatable {
    public var seq: UInt64
    public var timestampNs: UInt64
    public var width: UInt32
    public var height: UInt32
    public var logicalWidth: UInt32
    public var logicalHeight: UInt32
    public var displayOriginX: Int32
    public var displayOriginY: Int32
    public var frameHash: UInt64
    public var dirtyTileCount: UInt32
    public var totalTileCount: UInt32
    public var pixelFormat: UInt32
    public var reserved: UInt32

    public init(
        seq: UInt64 = 0,
        timestampNs: UInt64 = 0,
        width: UInt32 = 0,
        height: UInt32 = 0,
        logicalWidth: UInt32 = 0,
        logicalHeight: UInt32 = 0,
        displayOriginX: Int32 = 0,
        displayOriginY: Int32 = 0,
        frameHash: UInt64 = 0,
        dirtyTileCount: UInt32 = 0,
        totalTileCount: UInt32 = 0,
        pixelFormat: UInt32 = PIXEL_FORMAT_RGB888,
        reserved: UInt32 = 0
    ) {
        self.seq = seq
        self.timestampNs = timestampNs
        self.width = width
        self.height = height
        self.logicalWidth = logicalWidth
        self.logicalHeight = logicalHeight
        self.displayOriginX = displayOriginX
        self.displayOriginY = displayOriginY
        self.frameHash = frameHash
        self.dirtyTileCount = dirtyTileCount
        self.totalTileCount = totalTileCount
        self.pixelFormat = pixelFormat
        self.reserved = reserved
    }
}

public enum SharedFrameRingError: Error, Sendable, Equatable {
    case nameTooLong(String, maxBytes: Int)
    case invalidConfiguration(String)
    case systemCallFailed(String, errno: Int32)
    case invalidHeader(String)
    case frameTooLarge(requiredBytes: Int, slotCapacity: Int)
    case invalidPixelFormat(UInt32)
    case closed
}

public final class SharedFrameRing: @unchecked Sendable {
    private enum Backing: Sendable {
        case posixShm(name: String, unlinkOnClose: Bool)
        case file(path: String)
    }

    private let lock = NSLock()
    private var fd: Int32
    private var basePtr: UnsafeMutableRawPointer?
    private let mappedSize: Int
    private let backing: Backing
    private let writable: Bool

    public let slotCount: UInt32
    public let slotStride: UInt32
    public let headerBytes: Int

    public static func maxShmNameLength() -> Int {
        Int(clickround_pshm_namlen())
    }

    public static func normalizeShmName(_ raw: String) -> String {
        raw.hasPrefix("/") ? raw : "/" + raw
    }

    public static func bytesPerPixel(for pixelFormat: UInt32) -> Int? {
        switch pixelFormat {
        case PIXEL_FORMAT_RGB888:
            return 3
        case PIXEL_FORMAT_BGRA8888:
            return 4
        default:
            return nil
        }
    }

    public convenience init(
        shmName: String,
        maxPixelBytes: Int,
        slotCount: UInt32 = RING_SLOT_COUNT,
        create: Bool = true,
        unlinkOnClose: Bool = true
    ) throws {
        let normalized = Self.normalizeShmName(shmName)
        let maxLen = Self.maxShmNameLength()
        guard normalized.utf8.count <= maxLen else {
            throw SharedFrameRingError.nameTooLong(normalized, maxBytes: maxLen)
        }
        guard slotCount >= 1 else {
            throw SharedFrameRingError.invalidConfiguration("slotCount must be >= 1")
        }

        if create {
            guard maxPixelBytes > 0 else {
                throw SharedFrameRingError.invalidConfiguration("maxPixelBytes must be > 0")
            }
            let stride = Self.alignUp64(maxPixelBytes)
            let hdrBytes = max(RING_HEADER_BYTES, 64 + Int(slotCount) * 64)
            let totalBytes = hdrBytes + Int(slotCount) * stride

            _ = normalized.withCString { shm_unlink($0) }
            let openFlags = O_CREAT | O_EXCL | O_RDWR
            let newFd = normalized.withCString { cName in
                clickround_shm_open(cName, openFlags, mode_t(0o600))
            }
            guard newFd >= 0 else {
                let err = errno
                if err == ENAMETOOLONG {
                    throw SharedFrameRingError.nameTooLong(normalized, maxBytes: maxLen)
                }
                throw SharedFrameRingError.systemCallFailed("shm_open", errno: err)
            }

            do {
                try Self.truncateAndZero(fd: newFd, size: totalBytes)
                let ptr = try Self.mapMemory(fd: newFd, size: totalBytes, writable: true)
                try self.init(
                    fd: newFd,
                    basePtr: ptr,
                    mappedSize: totalBytes,
                    slotCount: slotCount,
                    slotStride: UInt32(stride),
                    headerBytes: hdrBytes,
                    backing: .posixShm(name: normalized, unlinkOnClose: unlinkOnClose),
                    writable: true,
                    initializeHeader: true
                )
            } catch {
                Self.closeFD(newFd)
                _ = normalized.withCString { shm_unlink($0) }
                throw error
            }
        } else {
            let openFd = normalized.withCString { cName in
                clickround_shm_open(cName, O_RDONLY, 0)
            }
            guard openFd >= 0 else {
                let err = errno
                if err == ENAMETOOLONG {
                    throw SharedFrameRingError.nameTooLong(normalized, maxBytes: maxLen)
                }
                throw SharedFrameRingError.systemCallFailed("shm_open", errno: err)
            }
            do {
                let totalBytes = try Self.statSize(fd: openFd)
                let ptr = try Self.mapMemory(fd: openFd, size: totalBytes, writable: false)
                try self.init(
                    fd: openFd,
                    basePtr: ptr,
                    mappedSize: totalBytes,
                    slotCount: 0,
                    slotStride: 0,
                    headerBytes: RING_HEADER_BYTES,
                    backing: .posixShm(name: normalized, unlinkOnClose: false),
                    writable: false,
                    initializeHeader: false
                )
            } catch {
                Self.closeFD(openFd)
                throw error
            }
        }
    }

    public convenience init(
        fileURL: URL,
        maxPixelBytes: Int,
        slotCount: UInt32 = RING_SLOT_COUNT,
        create: Bool = true
    ) throws {
        let path = fileURL.path
        guard slotCount >= 1 else {
            throw SharedFrameRingError.invalidConfiguration("slotCount must be >= 1")
        }

        if create {
            guard maxPixelBytes > 0 else {
                throw SharedFrameRingError.invalidConfiguration("maxPixelBytes must be > 0")
            }
            let stride = Self.alignUp64(maxPixelBytes)
            let hdrBytes = max(RING_HEADER_BYTES, 64 + Int(slotCount) * 64)
            let totalBytes = hdrBytes + Int(slotCount) * stride

            let openFd = path.withCString { cPath in
                open(cPath, O_CREAT | O_RDWR | O_TRUNC, mode_t(0o600))
            }
            guard openFd >= 0 else {
                throw SharedFrameRingError.systemCallFailed("open", errno: errno)
            }
            do {
                try Self.truncateAndZero(fd: openFd, size: totalBytes)
                let ptr = try Self.mapMemory(fd: openFd, size: totalBytes, writable: true)
                try self.init(
                    fd: openFd,
                    basePtr: ptr,
                    mappedSize: totalBytes,
                    slotCount: slotCount,
                    slotStride: UInt32(stride),
                    headerBytes: hdrBytes,
                    backing: .file(path: path),
                    writable: true,
                    initializeHeader: true
                )
            } catch {
                Self.closeFD(openFd)
                throw error
            }
        } else {
            let openFd = path.withCString { cPath in
                open(cPath, O_RDONLY)
            }
            guard openFd >= 0 else {
                throw SharedFrameRingError.systemCallFailed("open", errno: errno)
            }
            do {
                let totalBytes = try Self.statSize(fd: openFd)
                let ptr = try Self.mapMemory(fd: openFd, size: totalBytes, writable: false)
                try self.init(
                    fd: openFd,
                    basePtr: ptr,
                    mappedSize: totalBytes,
                    slotCount: 0,
                    slotStride: 0,
                    headerBytes: RING_HEADER_BYTES,
                    backing: .file(path: path),
                    writable: false,
                    initializeHeader: false
                )
            } catch {
                Self.closeFD(openFd)
                throw error
            }
        }
    }

    private init(
        fd: Int32,
        basePtr: UnsafeMutableRawPointer,
        mappedSize: Int,
        slotCount: UInt32,
        slotStride: UInt32,
        headerBytes: Int,
        backing: Backing,
        writable: Bool,
        initializeHeader: Bool
    ) throws {
        self.fd = fd
        self.basePtr = basePtr
        self.mappedSize = mappedSize
        self.backing = backing
        self.writable = writable

        if initializeHeader {
            self.slotCount = slotCount
            self.slotStride = slotStride
            self.headerBytes = headerBytes

            memset(basePtr, 0, headerBytes)
            let hdr = RingHeader(
                magic: RING_MAGIC,
                version: RING_VERSION,
                slotCount: slotCount,
                slotStride: slotStride,
                writeSeq: 0,
                latestSlot: 0,
                flags: 0
            )
            Self.writeRingHeader(hdr, to: basePtr)
            clickround_memory_barrier()
        } else {
            guard mappedSize >= RING_HEADER_BYTES else {
                munmap(basePtr, mappedSize)
                throw SharedFrameRingError.invalidHeader("Mapped size smaller than RING_HEADER_BYTES")
            }
            clickround_memory_barrier()
            let hdr = Self.readRingHeader(from: basePtr)
            guard hdr.magic == RING_MAGIC else {
                munmap(basePtr, mappedSize)
                throw SharedFrameRingError.invalidHeader("Invalid magic: \(hdr.magic)")
            }
            guard hdr.version == RING_VERSION else {
                munmap(basePtr, mappedSize)
                throw SharedFrameRingError.invalidHeader("Unsupported version: \(hdr.version)")
            }
            guard hdr.slotCount >= 1, hdr.slotStride >= 1 else {
                munmap(basePtr, mappedSize)
                throw SharedFrameRingError.invalidHeader("Invalid slotCount or slotStride")
            }
            let hdrBytes = max(RING_HEADER_BYTES, 64 + Int(hdr.slotCount) * 64)
            let required = hdrBytes + Int(hdr.slotCount) * Int(hdr.slotStride)
            guard mappedSize >= required else {
                munmap(basePtr, mappedSize)
                throw SharedFrameRingError.invalidHeader("Mapped file truncated")
            }
            self.slotCount = hdr.slotCount
            self.slotStride = hdr.slotStride
            self.headerBytes = hdrBytes
        }
    }

    deinit {
        close()
    }

    public func close() {
        lock.lock()
        defer { lock.unlock() }

        if let ptr = basePtr {
            munmap(ptr, mappedSize)
            basePtr = nil
        }
        if fd >= 0 {
            Self.closeFD(fd)
            fd = -1
        }
        if case .posixShm(let name, let unlinkOnClose) = backing, unlinkOnClose {
            _ = name.withCString { shm_unlink($0) }
        }
    }

    private static func closeFD(_ fd: Int32) {
        #if canImport(Darwin)
        _ = Darwin.close(fd)
        #elseif canImport(Glibc)
        _ = Glibc.close(fd)
        #endif
    }

    public func ringHeader() -> RingHeader? {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = basePtr else { return nil }
        clickround_memory_barrier()
        return Self.readRingHeader(from: ptr)
    }

    public func flags() -> UInt32 {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = basePtr else { return 0 }
        clickround_memory_barrier()
        return Self.loadUInt32(from: ptr, offset: 28)
    }

    public func setFlag(_ bit: UInt32, enabled: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard writable, let ptr = basePtr else { return }
        var current = Self.loadUInt32(from: ptr, offset: 28)
        if enabled {
            current |= bit
        } else {
            current &= ~bit
        }
        Self.storeUInt32(current, to: ptr, offset: 28)
        clickround_memory_barrier()
    }

    @discardableResult
    public func writeSlot(
        width: UInt32,
        height: UInt32,
        logicalWidth: UInt32,
        logicalHeight: UInt32,
        displayOriginX: Int32,
        displayOriginY: Int32,
        timestampNs: UInt64,
        frameHash: UInt64,
        dirtyTileCount: UInt32,
        totalTileCount: UInt32,
        pixelFormat: UInt32,
        writer: (UnsafeMutableRawPointer, Int) throws -> Void
    ) throws -> (seq: UInt64, slot: Int) {
        try writeSlotComputingDiff(
            width: width,
            height: height,
            logicalWidth: logicalWidth,
            logicalHeight: logicalHeight,
            displayOriginX: displayOriginX,
            displayOriginY: displayOriginY,
            timestampNs: timestampNs,
            pixelFormat: pixelFormat
        ) { pixelPtr, capacity in
            try writer(pixelPtr, capacity)
            return (frameHash, dirtyTileCount, totalTileCount)
        }
    }

    @discardableResult
    public func writeSlotComputingDiff(
        width: UInt32,
        height: UInt32,
        logicalWidth: UInt32,
        logicalHeight: UInt32,
        displayOriginX: Int32,
        displayOriginY: Int32,
        timestampNs: UInt64,
        pixelFormat: UInt32,
        writer: (UnsafeMutableRawPointer, Int) throws -> (frameHash: UInt64, dirtyTileCount: UInt32, totalTileCount: UInt32)
    ) throws -> (seq: UInt64, slot: Int) {
        guard let bpp = Self.bytesPerPixel(for: pixelFormat) else {
            throw SharedFrameRingError.invalidPixelFormat(pixelFormat)
        }
        let requiredBytes = Int(width) * Int(height) * bpp
        guard requiredBytes <= Int(slotStride) else {
            throw SharedFrameRingError.frameTooLarge(
                requiredBytes: requiredBytes,
                slotCapacity: Int(slotStride)
            )
        }

        lock.lock()
        defer { lock.unlock() }

        guard writable, let ptr = basePtr else {
            throw SharedFrameRingError.closed
        }

        let currentWriteSeq = Self.loadUInt64(from: ptr, offset: 16)
        let nextSeq = currentWriteSeq &+ 1
        let slot = Int((nextSeq - 1) % UInt64(slotCount))
        let slotHeaderOffset = 64 + slot * 64
        let pixelOffset = headerBytes + slot * Int(slotStride)

        Self.storeUInt64(0, to: ptr, offset: slotHeaderOffset)
        clickround_memory_barrier()

        let pixelPtr = ptr.advanced(by: pixelOffset)
        let meta = try writer(pixelPtr, Int(slotStride))

        let slotHeader = SlotHeader(
            seq: nextSeq,
            timestampNs: timestampNs,
            width: width,
            height: height,
            logicalWidth: logicalWidth,
            logicalHeight: logicalHeight,
            displayOriginX: displayOriginX,
            displayOriginY: displayOriginY,
            frameHash: meta.frameHash,
            dirtyTileCount: meta.dirtyTileCount,
            totalTileCount: meta.totalTileCount,
            pixelFormat: pixelFormat,
            reserved: 0
        )
        Self.writeSlotHeaderFieldsExceptSeq(slotHeader, to: ptr, slotHeaderOffset: slotHeaderOffset)
        clickround_memory_barrier()
        Self.storeUInt64(nextSeq, to: ptr, offset: slotHeaderOffset)
        clickround_memory_barrier()

        Self.storeUInt32(UInt32(slot), to: ptr, offset: 24)
        Self.storeUInt64(nextSeq, to: ptr, offset: 16)
        clickround_memory_barrier()

        return (nextSeq, slot)
    }

    public func readLatestSlot() -> (SlotHeader, Data)? {
        lock.lock()
        defer { lock.unlock() }

        guard let ptr = basePtr else { return nil }

        for _ in 0..<16 {
            clickround_memory_barrier()
            let writeSeq = Self.loadUInt64(from: ptr, offset: 16)
            if writeSeq == 0 {
                return nil
            }
            let latestSlot = Int(Self.loadUInt32(from: ptr, offset: 24))
            guard latestSlot >= 0, latestSlot < Int(slotCount) else {
                continue
            }
            clickround_memory_barrier()

            let slotHeaderOffset = 64 + latestSlot * 64
            let seqBefore = Self.loadUInt64(from: ptr, offset: slotHeaderOffset)
            if seqBefore == 0 || seqBefore != writeSeq {
                continue
            }
            clickround_memory_barrier()

            let header = Self.readSlotHeader(from: ptr, slotHeaderOffset: slotHeaderOffset, seq: seqBefore)
            guard let bpp = Self.bytesPerPixel(for: header.pixelFormat) else {
                continue
            }
            let pixelBytes = Int(header.width) * Int(header.height) * bpp
            guard pixelBytes >= 0, pixelBytes <= Int(slotStride) else {
                continue
            }

            let pixelOffset = headerBytes + latestSlot * Int(slotStride)
            let data = Data(bytes: ptr.advanced(by: pixelOffset), count: pixelBytes)

            clickround_memory_barrier()
            let seqAfter = Self.loadUInt64(from: ptr, offset: slotHeaderOffset)
            let writeSeqAfter = Self.loadUInt64(from: ptr, offset: 16)
            if seqAfter == seqBefore && seqAfter != 0 && writeSeqAfter == writeSeq {
                return (header, data)
            }
        }
        return nil
    }

    private static func alignUp64(_ value: Int) -> Int {
        max(64, ((value + 63) / 64) * 64)
    }

    private static func truncateAndZero(fd: Int32, size: Int) throws {
        if ftruncate(fd, off_t(size)) != 0 {
            throw SharedFrameRingError.systemCallFailed("ftruncate", errno: errno)
        }
    }

    private static func statSize(fd: Int32) throws -> Int {
        var st = stat()
        if fstat(fd, &st) != 0 {
            throw SharedFrameRingError.systemCallFailed("fstat", errno: errno)
        }
        return Int(st.st_size)
    }

    private static func mapMemory(fd: Int32, size: Int, writable: Bool) throws -> UnsafeMutableRawPointer {
        let prot: Int32 = writable ? (PROT_READ | PROT_WRITE) : PROT_READ
        let ptr = mmap(nil, size, prot, MAP_SHARED, fd, 0)
        let mapFailed = UnsafeMutableRawPointer(bitPattern: -1)
        guard let validPtr = ptr, validPtr != mapFailed else {
            throw SharedFrameRingError.systemCallFailed("mmap", errno: errno)
        }
        return validPtr
    }

    private static func loadUInt32(from base: UnsafeMutableRawPointer, offset: Int) -> UInt32 {
        UInt32(littleEndian: base.load(fromByteOffset: offset, as: UInt32.self))
    }

    private static func loadInt32(from base: UnsafeMutableRawPointer, offset: Int) -> Int32 {
        Int32(littleEndian: base.load(fromByteOffset: offset, as: Int32.self))
    }

    private static func loadUInt64(from base: UnsafeMutableRawPointer, offset: Int) -> UInt64 {
        UInt64(littleEndian: base.load(fromByteOffset: offset, as: UInt64.self))
    }

    private static func storeUInt32(_ value: UInt32, to base: UnsafeMutableRawPointer, offset: Int) {
        base.storeBytes(of: value.littleEndian, toByteOffset: offset, as: UInt32.self)
    }

    private static func storeInt32(_ value: Int32, to base: UnsafeMutableRawPointer, offset: Int) {
        base.storeBytes(of: value.littleEndian, toByteOffset: offset, as: Int32.self)
    }

    private static func storeUInt64(_ value: UInt64, to base: UnsafeMutableRawPointer, offset: Int) {
        base.storeBytes(of: value.littleEndian, toByteOffset: offset, as: UInt64.self)
    }

    private static func writeRingHeader(_ header: RingHeader, to base: UnsafeMutableRawPointer) {
        storeUInt32(header.magic, to: base, offset: 0)
        storeUInt32(header.version, to: base, offset: 4)
        storeUInt32(header.slotCount, to: base, offset: 8)
        storeUInt32(header.slotStride, to: base, offset: 12)
        storeUInt64(header.writeSeq, to: base, offset: 16)
        storeUInt32(header.latestSlot, to: base, offset: 24)
        storeUInt32(header.flags, to: base, offset: 28)
        storeUInt64(header.reserved0, to: base, offset: 32)
        storeUInt64(header.reserved1, to: base, offset: 40)
        storeUInt64(header.reserved2, to: base, offset: 48)
        storeUInt64(header.reserved3, to: base, offset: 56)
    }

    private static func readRingHeader(from base: UnsafeMutableRawPointer) -> RingHeader {
        RingHeader(
            magic: loadUInt32(from: base, offset: 0),
            version: loadUInt32(from: base, offset: 4),
            slotCount: loadUInt32(from: base, offset: 8),
            slotStride: loadUInt32(from: base, offset: 12),
            writeSeq: loadUInt64(from: base, offset: 16),
            latestSlot: loadUInt32(from: base, offset: 24),
            flags: loadUInt32(from: base, offset: 28),
            reserved0: loadUInt64(from: base, offset: 32),
            reserved1: loadUInt64(from: base, offset: 40),
            reserved2: loadUInt64(from: base, offset: 48),
            reserved3: loadUInt64(from: base, offset: 56)
        )
    }

    private static func writeSlotHeaderFieldsExceptSeq(
        _ header: SlotHeader,
        to base: UnsafeMutableRawPointer,
        slotHeaderOffset: Int
    ) {
        storeUInt64(header.timestampNs, to: base, offset: slotHeaderOffset + 8)
        storeUInt32(header.width, to: base, offset: slotHeaderOffset + 16)
        storeUInt32(header.height, to: base, offset: slotHeaderOffset + 20)
        storeUInt32(header.logicalWidth, to: base, offset: slotHeaderOffset + 24)
        storeUInt32(header.logicalHeight, to: base, offset: slotHeaderOffset + 28)
        storeInt32(header.displayOriginX, to: base, offset: slotHeaderOffset + 32)
        storeInt32(header.displayOriginY, to: base, offset: slotHeaderOffset + 36)
        storeUInt64(header.frameHash, to: base, offset: slotHeaderOffset + 40)
        storeUInt32(header.dirtyTileCount, to: base, offset: slotHeaderOffset + 48)
        storeUInt32(header.totalTileCount, to: base, offset: slotHeaderOffset + 52)
        storeUInt32(header.pixelFormat, to: base, offset: slotHeaderOffset + 56)
        storeUInt32(header.reserved, to: base, offset: slotHeaderOffset + 60)
    }

    private static func readSlotHeader(
        from base: UnsafeMutableRawPointer,
        slotHeaderOffset: Int,
        seq: UInt64
    ) -> SlotHeader {
        SlotHeader(
            seq: seq,
            timestampNs: loadUInt64(from: base, offset: slotHeaderOffset + 8),
            width: loadUInt32(from: base, offset: slotHeaderOffset + 16),
            height: loadUInt32(from: base, offset: slotHeaderOffset + 20),
            logicalWidth: loadUInt32(from: base, offset: slotHeaderOffset + 24),
            logicalHeight: loadUInt32(from: base, offset: slotHeaderOffset + 28),
            displayOriginX: loadInt32(from: base, offset: slotHeaderOffset + 32),
            displayOriginY: loadInt32(from: base, offset: slotHeaderOffset + 36),
            frameHash: loadUInt64(from: base, offset: slotHeaderOffset + 40),
            dirtyTileCount: loadUInt32(from: base, offset: slotHeaderOffset + 48),
            totalTileCount: loadUInt32(from: base, offset: slotHeaderOffset + 52),
            pixelFormat: loadUInt32(from: base, offset: slotHeaderOffset + 56),
            reserved: loadUInt32(from: base, offset: slotHeaderOffset + 60)
        )
    }
}
