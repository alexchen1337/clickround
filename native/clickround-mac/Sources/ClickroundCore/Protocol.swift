import Foundation

public enum WireMessageType: UInt8, Sendable, Equatable, Hashable, CaseIterable {
    case jsonCommand = 0x01
    case jsonResponse = 0x02
    case jsonEvent = 0x03
    case audioPcmFrame = 0x04
}

public enum ProtocolError: Error, Sendable, Equatable {
    case frameTooLarge(UInt32)
    case invalidMessageType(UInt8)
    case truncatedAudioFrame(expected: Int, actual: Int)
    case invalidUTF8
}

public enum JSONValue: Codable, Sendable, Equatable, Hashable {
    case string(String)
    case int(Int)
    case uint(UInt64)
    case double(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? container.decode(Int.self) {
            self = .int(i)
        } else if let u = try? container.decode(UInt64.self) {
            self = .uint(u)
        } else if let d = try? container.decode(Double.self) {
            self = .double(d)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let a = try? container.decode([JSONValue].self) {
            self = .array(a)
        } else if let o = try? container.decode([String: JSONValue].self) {
            self = .object(o)
        } else {
            throw DecodingError.typeMismatch(
                JSONValue.self,
                DecodingError.Context(
                    codingPath: decoder.codingPath,
                    debugDescription: "Unsupported JSON value"
                )
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let s):
            try container.encode(s)
        case .int(let i):
            try container.encode(i)
        case .uint(let u):
            try container.encode(u)
        case .double(let d):
            try container.encode(d)
        case .bool(let b):
            try container.encode(b)
        case .array(let a):
            try container.encode(a)
        case .object(let o):
            try container.encode(o)
        case .null:
            try container.encodeNil()
        }
    }

    public static func from(_ value: UInt64) -> JSONValue {
        if value <= UInt64(Int.max) {
            return .int(Int(value))
        }
        return .uint(value)
    }

    public var stringVal: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var doubleVal: Double? {
        switch self {
        case .double(let d):
            return d
        case .int(let i):
            return Double(i)
        case .uint(let u):
            return Double(u)
        default:
            return nil
        }
    }

    public var intVal: Int? {
        switch self {
        case .int(let i):
            return i
        case .uint(let u):
            return Int(exactly: u)
        case .double(let d):
            return Int(exactly: d)
        default:
            return nil
        }
    }

    public var uintVal: UInt64? {
        switch self {
        case .uint(let u):
            return u
        case .int(let i):
            return i >= 0 ? UInt64(i) : nil
        default:
            return nil
        }
    }

    public var boolVal: Bool? {
        if case .bool(let b) = self { return b }
        return nil
    }

    public var arrayVal: [JSONValue]? {
        if case .array(let a) = self { return a }
        return nil
    }

    public var objectVal: [String: JSONValue]? {
        if case .object(let o) = self { return o }
        return nil
    }

    public var isNull: Bool {
        if case .null = self { return true }
        return false
    }
}

extension JSONValue: ExpressibleByStringLiteral {
    public init(stringLiteral value: String) { self = .string(value) }
}

extension JSONValue: ExpressibleByIntegerLiteral {
    public init(integerLiteral value: Int) { self = .int(value) }
}

extension JSONValue: ExpressibleByFloatLiteral {
    public init(floatLiteral value: Double) { self = .double(value) }
}

extension JSONValue: ExpressibleByBooleanLiteral {
    public init(booleanLiteral value: Bool) { self = .bool(value) }
}

extension JSONValue: ExpressibleByArrayLiteral {
    public init(arrayLiteral elements: JSONValue...) { self = .array(elements) }
}

extension JSONValue: ExpressibleByDictionaryLiteral {
    public init(dictionaryLiteral elements: (String, JSONValue)...) {
        self = .object(Dictionary(uniqueKeysWithValues: elements))
    }
}

extension JSONValue: ExpressibleByNilLiteral {
    public init(nilLiteral: ()) { self = .null }
}

public struct DaemonCommand: Codable, Sendable, Equatable {
    public let id: String
    public let op: String
    public let params: [String: JSONValue]

    public init(id: String, op: String, params: [String: JSONValue] = [:]) {
        self.id = id
        self.op = op
        self.params = params
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.op = try container.decode(String.self, forKey: .op)
        self.params = try container.decodeIfPresent([String: JSONValue].self, forKey: .params) ?? [:]
    }
}

public struct DaemonResponse: Codable, Sendable, Equatable {
    public let id: String
    public let ok: Bool
    public let result: [String: JSONValue]?
    public let error: String?
    public let latencyUs: Int

    enum CodingKeys: String, CodingKey {
        case id
        case ok
        case result
        case error
        case latencyUs = "latency_us"
    }

    public init(
        id: String,
        ok: Bool,
        result: [String: JSONValue]? = nil,
        error: String? = nil,
        latencyUs: Int = 0
    ) {
        self.id = id
        self.ok = ok
        self.result = result
        self.error = error
        self.latencyUs = latencyUs
    }
}

public struct DaemonEvent: Codable, Sendable, Equatable {
    public let event: String
    public let data: [String: JSONValue]

    public init(event: String, data: [String: JSONValue] = [:]) {
        self.event = event
        self.data = data
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.event = try container.decode(String.self, forKey: .event)
        self.data = try container.decodeIfPresent([String: JSONValue].self, forKey: .data) ?? [:]
    }
}

public struct AudioPCMFrame: Sendable, Equatable {
    public static let headerByteCount = 16

    public let timestampNs: UInt64
    public let sampleRate: UInt32
    public let samples: [Float]

    public init(timestampNs: UInt64, sampleRate: UInt32, samples: [Float]) {
        self.timestampNs = timestampNs
        self.sampleRate = sampleRate
        self.samples = samples
    }

    public func encodePayload() -> Data {
        let numSamples = UInt32(samples.count)
        var data = Data(capacity: Self.headerByteCount + samples.count * 4)

        var tsLE = timestampNs.littleEndian
        withUnsafeBytes(of: &tsLE) { data.append(contentsOf: $0) }

        var srLE = sampleRate.littleEndian
        withUnsafeBytes(of: &srLE) { data.append(contentsOf: $0) }

        var countLE = numSamples.littleEndian
        withUnsafeBytes(of: &countLE) { data.append(contentsOf: $0) }

        for sample in samples {
            var bitsLE = sample.bitPattern.littleEndian
            withUnsafeBytes(of: &bitsLE) { data.append(contentsOf: $0) }
        }
        return data
    }

    public static func decodePayload(_ data: Data) throws -> AudioPCMFrame {
        guard data.count >= headerByteCount else {
            throw ProtocolError.truncatedAudioFrame(expected: headerByteCount, actual: data.count)
        }

        let bytes = [UInt8](data)
        let timestampNs = readUInt64LE(bytes, offset: 0)
        let sampleRate = readUInt32LE(bytes, offset: 8)
        let numSamples = readUInt32LE(bytes, offset: 12)

        let expectedCount = headerByteCount + Int(numSamples) * 4
        guard bytes.count == expectedCount else {
            throw ProtocolError.truncatedAudioFrame(expected: expectedCount, actual: bytes.count)
        }

        var samples = [Float]()
        samples.reserveCapacity(Int(numSamples))
        var offset = headerByteCount
        for _ in 0..<Int(numSamples) {
            let bits = readUInt32LE(bytes, offset: offset)
            samples.append(Float(bitPattern: bits))
            offset += 4
        }

        return AudioPCMFrame(timestampNs: timestampNs, sampleRate: sampleRate, samples: samples)
    }

    private static func readUInt32LE(_ bytes: [UInt8], offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }

    private static func readUInt64LE(_ bytes: [UInt8], offset: Int) -> UInt64 {
        var result: UInt64 = 0
        for i in 0..<8 {
            result |= UInt64(bytes[offset + i]) << (i * 8)
        }
        return result
    }
}

public enum WireCodec {
    public static let maxPayloadBytes: UInt32 = 64 * 1024 * 1024

    public static func encodeFrame(type: WireMessageType, payload: Data) -> Data {
        let len = UInt32(payload.count)
        var frame = Data(capacity: 5 + payload.count)
        var lenLE = len.littleEndian
        withUnsafeBytes(of: &lenLE) { frame.append(contentsOf: $0) }
        frame.append(type.rawValue)
        frame.append(payload)
        return frame
    }

    public static func encodeJSONCommand(_ command: DaemonCommand) throws -> Data {
        let payload = try JSONEncoder().encode(command)
        return encodeFrame(type: .jsonCommand, payload: payload)
    }

    public static func encodeJSONResponse(_ response: DaemonResponse) throws -> Data {
        let payload = try JSONEncoder().encode(response)
        return encodeFrame(type: .jsonResponse, payload: payload)
    }

    public static func encodeJSONEvent(_ event: DaemonEvent) throws -> Data {
        let payload = try JSONEncoder().encode(event)
        return encodeFrame(type: .jsonEvent, payload: payload)
    }

    public static func encodeAudioFrame(_ frame: AudioPCMFrame) -> Data {
        encodeFrame(type: .audioPcmFrame, payload: frame.encodePayload())
    }
}

public struct WireFrameDecoder: Sendable {
    private var buffer: [UInt8] = []
    private var readOffset: Int = 0
    private let maxPayloadBytes: UInt32

    public init(maxPayloadBytes: UInt32 = WireCodec.maxPayloadBytes) {
        self.maxPayloadBytes = maxPayloadBytes
    }

    public mutating func append(_ data: Data) -> [(WireMessageType, Data)] {
        if !data.isEmpty {
            buffer.append(contentsOf: data)
        }

        var frames: [(WireMessageType, Data)] = []
        while buffer.count - readOffset >= 5 {
            let payloadLen = UInt32(buffer[readOffset])
                | (UInt32(buffer[readOffset + 1]) << 8)
                | (UInt32(buffer[readOffset + 2]) << 16)
                | (UInt32(buffer[readOffset + 3]) << 24)
            let typeByte = buffer[readOffset + 4]

            if payloadLen > maxPayloadBytes {
                buffer.removeAll(keepingCapacity: true)
                readOffset = 0
                break
            }

            let totalLen = 5 + Int(payloadLen)
            if buffer.count - readOffset < totalLen {
                break
            }

            let payload = Data(buffer[(readOffset + 5)..<(readOffset + totalLen)])
            readOffset += totalLen

            if let msgType = WireMessageType(rawValue: typeByte) {
                frames.append((msgType, payload))
            }
        }

        compactIfNeeded()
        return frames
    }

    public mutating func reset() {
        buffer.removeAll(keepingCapacity: false)
        readOffset = 0
    }

    private mutating func compactIfNeeded() {
        if readOffset == buffer.count {
            buffer.removeAll(keepingCapacity: true)
            readOffset = 0
        } else if readOffset >= 4096 && readOffset * 2 >= buffer.count {
            buffer.removeFirst(readOffset)
            readOffset = 0
        }
    }
}
