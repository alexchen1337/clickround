import AVFoundation
import ClickroundCore
import Foundation

public enum AudioCaptureError: Error, Sendable {
    case permissionDenied
    case noInputDevice
    case formatUnavailable
    case alreadyRunning
}

private final class AudioTapState: @unchecked Sendable {
    private let converter: AVAudioConverter
    private let targetFormat: AVAudioFormat
    private let chunkSamples: Int
    private let onFrame: @Sendable (AudioPCMFrame) -> Void
    private let lock = NSLock()
    private var accumulator: [Float] = []

    init(
        converter: AVAudioConverter,
        targetFormat: AVAudioFormat,
        chunkSamples: Int = 320,
        onFrame: @escaping @Sendable (AudioPCMFrame) -> Void
    ) {
        self.converter = converter
        self.targetFormat = targetFormat
        self.chunkSamples = chunkSamples
        self.onFrame = onFrame
    }

    func process(buffer: AVAudioPCMBuffer) {
        let ratio = targetFormat.sampleRate / max(1.0, buffer.format.sampleRate)
        let outCapacity = AVAudioFrameCount(ceil(Double(buffer.frameLength) * ratio)) + 16
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCapacity) else {
            return
        }

        var didProvideInput = false
        var convError: NSError?
        let status = converter.convert(to: outBuffer, error: &convError) { _, outStatus in
            if didProvideInput {
                outStatus.pointee = .noDataNow
                return nil
            }
            didProvideInput = true
            outStatus.pointee = .haveData
            return buffer
        }

        guard status != .error, convError == nil, outBuffer.frameLength > 0,
              let channelData = outBuffer.floatChannelData
        else {
            return
        }

        let ptr = channelData[0]
        let count = Int(outBuffer.frameLength)
        let samples = UnsafeBufferPointer(start: ptr, count: count)

        var readyChunks: [[Float]] = []
        lock.lock()
        accumulator.append(contentsOf: samples)
        while accumulator.count >= chunkSamples {
            let chunk = Array(accumulator.prefix(chunkSamples))
            accumulator.removeFirst(chunkSamples)
            readyChunks.append(chunk)
        }
        lock.unlock()

        for chunk in readyChunks {
            let ts = DispatchTime.now().uptimeNanoseconds
            let frame = AudioPCMFrame(
                timestampNs: ts,
                sampleRate: UInt32(targetFormat.sampleRate),
                samples: chunk
            )
            onFrame(frame)
        }
    }
}

private func installAudioTapNonIsolated(
    inputNode: AVAudioInputNode,
    inputFormat: AVAudioFormat,
    tapState: AudioTapState
) {
    inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { buffer, _ in
        tapState.process(buffer: buffer)
    }
}

public final class AudioCapture: @unchecked Sendable {
    public typealias AudioFrameHandler = @Sendable (AudioPCMFrame) -> Void

    public static let sampleRate: Double = 16_000.0
    public static let chunkSamples: Int = 320

    private let lock = NSLock()
    private var engine: AVAudioEngine?
    private var onFrame: AudioFrameHandler?
    private var running: Bool = false

    public init(onFrame: AudioFrameHandler? = nil) {
        self.onFrame = onFrame
    }

    public func setOnFrame(_ handler: AudioFrameHandler?) {
        lock.lock()
        onFrame = handler
        lock.unlock()
    }

    public var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return running
    }

    public static func hasMicrophonePermission() -> Bool {
        AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    }

    @discardableResult
    public func start(sampleRate: Double = 16_000.0, chunkMs: Int = 20) throws -> (sampleRate: Int, chunkSamples: Int) {
        guard Self.hasMicrophonePermission() else {
            throw AudioCaptureError.permissionDenied
        }

        let targetRate = max(8_000.0, sampleRate)
        let targetChunkMs = max(5, chunkMs)
        let targetChunkSamples = max(1, Int((targetRate * Double(targetChunkMs) / 1_000.0).rounded()))

        lock.lock()
        if running {
            lock.unlock()
            throw AudioCaptureError.alreadyRunning
        }
        let handler = onFrame
        lock.unlock()

        let audioEngine = AVAudioEngine()
        let inputNode = audioEngine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.channelCount > 0, inputFormat.sampleRate > 0 else {
            throw AudioCaptureError.noInputDevice
        }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: targetRate,
            channels: 1,
            interleaved: false
        ),
        let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            throw AudioCaptureError.formatUnavailable
        }

        let tapState = AudioTapState(
            converter: converter,
            targetFormat: targetFormat,
            chunkSamples: targetChunkSamples
        ) { frame in
            handler?(frame)
        }

        installAudioTapNonIsolated(inputNode: inputNode, inputFormat: inputFormat, tapState: tapState)
        audioEngine.prepare()
        try audioEngine.start()

        lock.lock()
        engine = audioEngine
        running = true
        lock.unlock()

        return (Int(targetRate.rounded()), targetChunkSamples)
    }

    public func stop() {
        lock.lock()
        let activeEngine = engine
        engine = nil
        running = false
        lock.unlock()

        guard let activeEngine else { return }
        activeEngine.inputNode.removeTap(onBus: 0)
        activeEngine.stop()
    }
}
