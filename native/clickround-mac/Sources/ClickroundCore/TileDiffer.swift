import Foundation

public final class TileDiffer: @unchecked Sendable {
    public static let tileSize: Int = 32
    public static let fnvOffsetBasis: UInt64 = 0xcbf29ce484222325
    public static let fnvPrime: UInt64 = 0x100000001b3

    private let lock = NSLock()
    private var previousTileHashes: [UInt64] = []
    private var lastWidth: Int = 0
    private var lastHeight: Int = 0
    private var lastPixelFormat: UInt32 = 0

    public init() {}

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        previousTileHashes.removeAll(keepingCapacity: true)
        lastWidth = 0
        lastHeight = 0
        lastPixelFormat = 0
    }

    public func diff(
        data: Data,
        width: Int,
        height: Int,
        pixelFormat: UInt32
    ) -> (frameHash: UInt64, dirtyTileCount: UInt32, totalTileCount: UInt32) {
        guard let bpp = SharedFrameRing.bytesPerPixel(for: pixelFormat) else {
            return (0, 0, 0)
        }
        return data.withUnsafeBytes { rawBuf in
            diff(
                buffer: rawBuf,
                width: width,
                height: height,
                bytesPerRow: width * bpp,
                bytesPerPixel: bpp,
                pixelFormat: pixelFormat
            )
        }
    }

    public func diff(
        buffer: UnsafeRawBufferPointer,
        width: Int,
        height: Int,
        bytesPerRow: Int,
        bytesPerPixel: Int,
        pixelFormat: UInt32
    ) -> (frameHash: UInt64, dirtyTileCount: UInt32, totalTileCount: UInt32) {
        guard width > 0, height > 0, bytesPerPixel > 0, bytesPerRow >= width * bytesPerPixel else {
            return (0, 0, 0)
        }
        let requiredBytes = (height - 1) * bytesPerRow + width * bytesPerPixel
        guard let base = buffer.baseAddress, buffer.count >= requiredBytes else {
            return (0, 0, 0)
        }

        let tilesX = (width + Self.tileSize - 1) / Self.tileSize
        let tilesY = (height + Self.tileSize - 1) / Self.tileSize
        let totalTiles = tilesX * tilesY

        var currentHashes = [UInt64](repeating: 0, count: totalTiles)
        let bytes = base.assumingMemoryBound(to: UInt8.self)

        var frameHash = Self.fnvOffsetBasis
        frameHash = (frameHash ^ UInt64(width)) &* Self.fnvPrime
        frameHash = (frameHash ^ UInt64(height)) &* Self.fnvPrime
        frameHash = (frameHash ^ UInt64(pixelFormat)) &* Self.fnvPrime

        for ty in 0..<tilesY {
            let yStart = ty * Self.tileSize
            let yEnd = min(height, yStart + Self.tileSize)

            for tx in 0..<tilesX {
                let xStart = tx * Self.tileSize
                let xEnd = min(width, xStart + Self.tileSize)
                let rowBytes = (xEnd - xStart) * bytesPerPixel
                let xByteOffset = xStart * bytesPerPixel

                var tileHash = Self.fnvOffsetBasis
                for y in yStart..<yEnd {
                    let rowPtr = bytes.advanced(by: y * bytesPerRow + xByteOffset)
                    for idx in 0..<rowBytes {
                        tileHash ^= UInt64(rowPtr[idx])
                        tileHash &*= Self.fnvPrime
                    }
                }

                let tileIndex = ty * tilesX + tx
                currentHashes[tileIndex] = tileHash

                var mixed = tileHash
                for _ in 0..<8 {
                    frameHash ^= (mixed & 0xff)
                    frameHash &*= Self.fnvPrime
                    mixed >>= 8
                }
            }
        }

        lock.lock()
        defer { lock.unlock() }

        let dimensionChanged = (
            lastWidth != width
                || lastHeight != height
                || lastPixelFormat != pixelFormat
                || previousTileHashes.count != totalTiles
        )

        var dirtyCount: UInt32 = 0
        if dimensionChanged {
            dirtyCount = UInt32(totalTiles)
        } else {
            for i in 0..<totalTiles where currentHashes[i] != previousTileHashes[i] {
                dirtyCount &+= 1
            }
        }

        previousTileHashes = currentHashes
        lastWidth = width
        lastHeight = height
        lastPixelFormat = pixelFormat

        return (frameHash, dirtyCount, UInt32(totalTiles))
    }
}
