import Accelerate
import ClickroundCore
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

public enum ScreenStreamerError: Error, Sendable {
    case permissionDenied
    case noDisplayFound
    case alreadyRunning
    case startFailed(String)
}

private final class AsyncResultBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var result: Result<T, Error>?

    func set(_ value: Result<T, Error>) {
        lock.lock()
        result = value
        lock.unlock()
    }

    func get() -> Result<T, Error> {
        lock.lock()
        defer { lock.unlock() }
        return result!
    }
}

public final class ScreenStreamer: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    public typealias FrameReadyHandler = @Sendable (UInt64, Int, UInt32, UInt32, UInt64) -> Void

    private let ring: SharedFrameRing
    private let tileDiffer = TileDiffer()
    private let captureQueue = DispatchQueue(label: "com.clickround.screencapture", qos: .userInteractive)
    private let stateLock = NSLock()

    private var stream: SCStream?
    private var running: Bool = false
    private var logicalWidth: UInt32 = 1280
    private var logicalHeight: UInt32 = 800
    private var displayOriginX: Int32 = 0
    private var displayOriginY: Int32 = 0
    private var lastEmitNs: UInt64 = 0
    private var onFrameReady: FrameReadyHandler?

    public init(ring: SharedFrameRing, onFrameReady: FrameReadyHandler? = nil) {
        self.ring = ring
        self.onFrameReady = onFrameReady
        super.init()
    }

    public func setOnFrameReady(_ handler: FrameReadyHandler?) {
        stateLock.lock()
        onFrameReady = handler
        stateLock.unlock()
    }

    public var isRunning: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return running
    }

    public static func roundToMultipleOf32(_ value: Int) -> Int {
        max(32, ((value + 16) / 32) * 32)
    }

    @discardableResult
    public func start(fps: Int, width: Int, height: Int) throws -> (width: Int, height: Int, fps: Int) {
        guard CGPreflightScreenCaptureAccess() else {
            throw ScreenStreamerError.permissionDenied
        }

        stateLock.lock()
        if running {
            stateLock.unlock()
            throw ScreenStreamerError.alreadyRunning
        }
        stateLock.unlock()

        let targetFPS = max(1, min(120, fps))
        let targetWidth = Self.roundToMultipleOf32(max(32, width))
        let targetHeight = Self.roundToMultipleOf32(max(32, height))

        let sem = DispatchSemaphore(value: 0)
        let box = AsyncResultBox<(SCStream, UInt32, UInt32, Int32, Int32)>()

        Task.detached { [weak self] in
            guard let self else {
                box.set(.failure(ScreenStreamerError.startFailed("ScreenStreamer deallocated")))
                sem.signal()
                return
            }
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(
                    false,
                    onScreenWindowsOnly: true
                )
                let mainID = CGMainDisplayID()
                guard let display = content.displays.first(where: { $0.displayID == mainID })
                    ?? content.displays.first
                else {
                    throw ScreenStreamerError.noDisplayFound
                }

                let bounds = CGDisplayBounds(display.displayID)
                let logW = UInt32(max(1, Int(bounds.size.width.rounded())))
                let logH = UInt32(max(1, Int(bounds.size.height.rounded())))
                let orgX = Int32(bounds.origin.x.rounded())
                let orgY = Int32(bounds.origin.y.rounded())

                let selfPID = ProcessInfo.processInfo.processIdentifier
                let excludedApps = content.applications.filter { $0.processID == selfPID }
                let filter = SCContentFilter(
                    display: display,
                    excludingApplications: excludedApps,
                    exceptingWindows: []
                )

                let config = SCStreamConfiguration()
                config.pixelFormat = kCVPixelFormatType_32BGRA
                config.width = targetWidth
                config.height = targetHeight
                config.scalesToFit = true
                config.showsCursor = true
                config.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(targetFPS))
                config.queueDepth = 3

                let newStream = SCStream(filter: filter, configuration: config, delegate: self)
                try newStream.addStreamOutput(
                    self,
                    type: .screen,
                    sampleHandlerQueue: self.captureQueue
                )
                try await newStream.startCapture()
                box.set(.success((newStream, logW, logH, orgX, orgY)))
            } catch {
                box.set(.failure(error))
            }
            sem.signal()
        }

        sem.wait()
        let started = try box.get().get()

        tileDiffer.reset()

        stateLock.lock()
        stream = started.0
        logicalWidth = started.1
        logicalHeight = started.2
        displayOriginX = started.3
        displayOriginY = started.4
        lastEmitNs = 0
        running = true
        stateLock.unlock()

        ring.setFlag(FLAG_STREAM_RUNNING, enabled: true)
        return (targetWidth, targetHeight, targetFPS)
    }

    public func stop() {
        stateLock.lock()
        let activeStream = stream
        stream = nil
        running = false
        stateLock.unlock()

        ring.setFlag(FLAG_STREAM_RUNNING, enabled: false)

        guard let activeStream else { return }

        let sem = DispatchSemaphore(value: 0)
        Task.detached {
            _ = try? await activeStream.stopCapture()
            sem.signal()
        }
        _ = sem.wait(timeout: .now() + 2.0)
    }

    public func stream(_ stream: SCStream, didStopWithError error: any Error) {
        stateLock.lock()
        if self.stream === stream {
            self.stream = nil
            self.running = false
        }
        stateLock.unlock()
        ring.setFlag(FLAG_STREAM_RUNNING, enabled: false)
    }

    public func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .screen else { return }
        guard CMSampleBufferIsValid(sampleBuffer), CMSampleBufferDataIsReady(sampleBuffer) else {
            return
        }

        if let attachmentsArray = CMSampleBufferGetSampleAttachmentsArray(
            sampleBuffer,
            createIfNecessary: false
        ) as? [[String: Any]],
           let first = attachmentsArray.first,
           let statusRaw = first[SCStreamFrameInfo.status.rawValue] as? Int,
           let status = SCFrameStatus(rawValue: statusRaw),
           status != .complete
        {
            return
        }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let srcBase = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return
        }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let srcRowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard width > 0, height > 0 else { return }

        stateLock.lock()
        let isActive = running
        let logW = logicalWidth
        let logH = logicalHeight
        let orgX = displayOriginX
        let orgY = displayOriginY
        let previousEmitNs = lastEmitNs
        let handler = onFrameReady
        stateLock.unlock()

        guard isActive else { return }

        let dstRowBytes = width * 3
        let dstByteCount = dstRowBytes * height
        let nowNs = DispatchTime.now().uptimeNanoseconds

        var diffResult: (frameHash: UInt64, dirtyTileCount: UInt32, totalTileCount: UInt32) = (0, 0, 0)

        var srcBuffer = vImage_Buffer(
            data: srcBase,
            height: vImagePixelCount(height),
            width: vImagePixelCount(width),
            rowBytes: srcRowBytes
        )

        do {
            let written = try ring.writeSlotComputingDiff(
                width: UInt32(width),
                height: UInt32(height),
                logicalWidth: logW,
                logicalHeight: logH,
                displayOriginX: orgX,
                displayOriginY: orgY,
                timestampNs: nowNs,
                pixelFormat: PIXEL_FORMAT_RGB888
            ) { dstPtr, capacity in
                guard dstByteCount <= capacity else {
                    throw SharedFrameRingError.frameTooLarge(
                        requiredBytes: dstByteCount,
                        slotCapacity: capacity
                    )
                }
                var dstBuffer = vImage_Buffer(
                    data: dstPtr,
                    height: vImagePixelCount(height),
                    width: vImagePixelCount(width),
                    rowBytes: dstRowBytes
                )
                let err = vImageConvert_BGRA8888toRGB888(
                    &srcBuffer,
                    &dstBuffer,
                    vImage_Flags(kvImageNoFlags)
                )
                guard err == kvImageNoError else {
                    throw ScreenStreamerError.startFailed("vImageConvert_BGRA8888toRGB888 failed: \(err)")
                }

                let rawBuf = UnsafeRawBufferPointer(start: dstPtr, count: dstByteCount)
                diffResult = self.tileDiffer.diff(
                    buffer: rawBuf,
                    width: width,
                    height: height,
                    bytesPerRow: dstRowBytes,
                    bytesPerPixel: 3,
                    pixelFormat: PIXEL_FORMAT_RGB888
                )
                return diffResult
            }

            let elapsedSinceEmitNs = nowNs &- previousEmitNs
            if diffResult.dirtyTileCount > 0 || previousEmitNs == 0 || elapsedSinceEmitNs >= 1_000_000_000 {
                stateLock.lock()
                lastEmitNs = nowNs
                stateLock.unlock()

                handler?(
                    written.seq,
                    written.slot,
                    diffResult.dirtyTileCount,
                    diffResult.totalTileCount,
                    diffResult.frameHash
                )
            }
        } catch {
            return
        }
    }
}
